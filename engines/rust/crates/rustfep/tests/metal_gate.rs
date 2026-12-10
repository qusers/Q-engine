//! Criterion T10 (a), (b), (c1) and (d), and the supplementary analysis S1
//! (docs/metal.md, written before the kernels, S1 before its run): the opt-in Metal GPU path against the CPU fast mode, which is
//! within policy A of the exact mode (bit-identical to Q `ebb00769`).
//! (c2), (e), (f), (g) and (h) are checked by `scripts/bench/metal_check.py`,
//! `relaxed_gate`, `thrombin_dg.py metal` and the benchmark.
//!
//!   cargo test --release --features metal --test metal_gate
//!   RUSTFEP_THREADS=4 cargo test --release --features metal --test metal_gate \
//!       -- --ignored --nocapture        # (d), about ten minutes
#![cfg(all(feature = "metal", target_os = "macos"))]

use rustfep::energy_file::q_state_energies;
use rustfep::md::{Energies, MetalCheck, System};
use rustfep::reference::fixture;
use rustfep::{fep, input, restart, topology};
use serde_json::Value;

/// f32 unit round-off.
const U: f64 = 1.0 / 16_777_216.0;

/// Thrombin (arithmetic rule, LRF, SHAKE) from the relaxed restart, with
/// `edit` applied to the input text.
fn thrombin_with(edit: impl Fn(&str) -> String) -> (System, Vec<f64>, Vec<f64>) {
    let meta: Value = serde_json::from_str(
        &std::fs::read_to_string(fixture("solvated/thrombin_relaxed.json")).unwrap(),
    )
    .unwrap();
    let top = topology::read(&fixture("solvated/thrombin.top")).unwrap();
    let fep = fep::load(
        &std::fs::read_to_string(fixture("solvated/thrombin_mid.fep")).unwrap(),
        &top,
    )
    .unwrap();
    let inp = input::parse(&edit(meta["input"].as_str().unwrap())).unwrap();
    let mut sys = System::new(&top, Some(&fep), &inp);
    let data = std::fs::read(fixture("solvated/thrombin_relaxed.re")).unwrap();
    let r = restart::Restart::read(&data, top.nat_pro, false).unwrap();
    let n = sys.restraints.shells.len();
    if let Some(t) = r.theta_corr(n).unwrap() {
        for (s, t) in sys.restraints.shells.iter_mut().zip(t) {
            s.theta_corr = t;
        }
    }
    (sys, r.x, r.v)
}

fn thrombin() -> (System, Vec<f64>, Vec<f64>) {
    thrombin_with(str::to_string)
}

/// Na⁺–benzene in water with the geometric rule, Q's frame 0:
/// `na_water_geometric_cut` (SPC kernels, 10 Å cut-offs) or
/// `na_water_3atom` (three-atom solvent kernels).
fn solvent_case(case: &str) -> (System, Vec<f64>, Vec<f64>) {
    let meta: Value = serde_json::from_str(
        &std::fs::read_to_string(fixture(&format!("solvent/{case}.json"))).unwrap(),
    )
    .unwrap();
    let raw = std::fs::read(fixture(&format!("solvent/{case}.f64"))).unwrap();
    let all: Vec<f64> = raw
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect();
    let top = topology::read(&fixture(&format!("solvent/{case}.top"))).unwrap();
    let fep = fep::load(
        &std::fs::read_to_string(fixture("solvent/na_water.fep")).unwrap(),
        &top,
    )
    .unwrap();
    let inp = input::parse(meta["input"].as_str().unwrap()).unwrap();
    let n = 3 * top.nat_pro;
    let sys = System::new(&top, Some(&fep), &inp);
    (sys, all[..n].to_vec(), all[n..2 * n].to_vec())
}

fn make(name: &str) -> (System, Vec<f64>, Vec<f64>) {
    if name == "thrombin" {
        thrombin()
    } else {
        solvent_case(name)
    }
}

fn gpu_energies(e: &Energies) -> [f64; 6] {
    [e.pp_el, e.pp_vdw, e.pw_el, e.pw_vdw, e.ww_el, e.ww_vdw]
}

const ENERGY_NAMES: [&str; 6] = ["pp_el", "pp_vdw", "pw_el", "pw_vdw", "ww_el", "ww_vdw"];

/// (a) 1–4 for a gradient and the six GPU energies against a reference,
/// with the absolute sums of `check`. Returns the largest ratio to a bound
/// and the largest absolute gradient difference.
fn within_policy(
    label: &str,
    gradient: &[f64],
    energies: [f64; 6],
    reference_gradient: &[f64],
    reference_energies: [f64; 6],
    check: &MetalCheck,
) -> (f64, f64) {
    let r = &check.reference;
    let n = gradient.len();
    let (mut worst, mut worst_abs, mut square) = (0.0f64, 0.0f64, 0.0f64);
    for k in 0..n {
        let diff = (gradient[k] - reference_gradient[k]).abs();
        let bound = 100.0 * U * r.abs[k] + 1e-9;
        assert!(
            diff <= bound,
            "{label}: gradient {k}: |{} - {}| = {diff:e} > {bound:e}",
            gradient[k],
            reference_gradient[k]
        );
        worst = worst.max(diff / bound);
        worst_abs = worst_abs.max(diff);
        square += diff * diff;
    }
    // 2: independent pair errors.
    let norm = square.sqrt();
    let bound = 100.0 * U * r.squares.sqrt() + 1e-9 * (n as f64).sqrt();
    assert!(
        norm <= bound,
        "{label}: gradient 2-norm {norm:e} > {bound:e}"
    );
    worst = worst.max(norm / bound);
    // 3: energies.
    for k in 0..6 {
        let factor = if k % 2 == 0 { 16.0 } else { 80.0 };
        let bound = factor * U * r.energy_abs[k] + 1e-9 * (1.0 + reference_energies[k].abs());
        let diff = (energies[k] - reference_energies[k]).abs();
        assert!(
            diff <= bound,
            "{label}: {}: |{} - {}| = {diff:e} > {bound:e}",
            ENERGY_NAMES[k],
            energies[k],
            reference_energies[k]
        );
        worst = worst.max(diff / bound);
    }
    // 4: Newton's third law for the GPU terms.
    let mut net = 0.0f64;
    for c in 0..3 {
        let total: f64 = check.gpu.iter().skip(c).step_by(3).sum();
        assert!(
            total.abs() <= 1e-6,
            "{label}: summed GPU gradient {c}: {total:e}"
        );
        net = net.max(total.abs());
    }
    println!("{label}: largest component of the summed GPU gradient {net:.3e} kcal/mol/A");
    // The f64 evaluation of the neighbour table equals Q's kernels on the
    // lists (to summation order), so the absolute sums belong to the same
    // terms.
    for k in 0..n {
        let diff = (r.gradient[k] - check.cpu[k]).abs();
        assert!(
            diff <= 1e-10 * (1.0 + r.abs[k]),
            "{label}: neighbour table differs from the lists at {k}: {diff:e}"
        );
    }
    (worst, worst_abs)
}

fn norm(v: &[f64]) -> f64 {
    v.iter().map(|a| a * a).sum::<f64>().sqrt()
}

/// (a): the first force call, Metal against the fast mode.
fn static_check(name: &str) {
    let (mut fast, x, _) = make(name);
    let (mut metal, _, _) = make(name);
    fast.set_metal(false).unwrap();
    fast.set_fast(true);
    metal.set_metal(true).unwrap();
    assert!(metal.metal() && !fast.metal() && fast.fast());
    fast.make_pair_lists(&x);
    metal.make_pair_lists(&x);
    let (ef, df) = fast.pot_energy(0, &x);
    let (em, dm) = metal.pot_energy(0, &x);
    let check = metal.metal_check(&x).unwrap();
    let (worst, worst_abs) =
        within_policy(name, &dm, gpu_energies(&em), &df, gpu_energies(&ef), &check);
    // 5: the CPU's energies are the fast mode's, bit for bit.
    let cpu = |e: &Energies| {
        let mut v = vec![
            e.lrf,
            e.bond,
            e.angle,
            e.torsion,
            e.improper,
            e.w_bond,
            e.w_angle,
            e.w_torsion,
            e.w_improper,
            e.fix,
            e.shell,
            e.radial,
            e.water_pol,
            e.restraints.protein,
        ];
        v.extend(&e.restraints.states);
        for q in &e.q {
            v.extend([q.qq_el, q.qq_vdw, q.qp_el, q.qp_vdw]);
        }
        for q in &e.qw {
            v.extend([q.0, q.1]);
        }
        for q in &e.q_bonded {
            v.extend(q);
        }
        v.iter().map(|a| a.to_bits()).collect::<Vec<u64>>()
    };
    assert_eq!(
        cpu(&em),
        cpu(&ef),
        "{name}: a CPU energy differs from the fast mode"
    );
    let differing = (0..x.len()).filter(|&k| dm[k] != df[k]).count();
    assert!(differing > 0, "{name}: the Metal path was not active");
    let diff: Vec<f64> = (0..x.len()).map(|k| dm[k] - df[k]).collect();
    let sizes = metal.list_sizes();
    println!(
        "{name}: lists pp {} pw {} ww {}; worst ratio to a bound {worst:.4}; largest |dg| \
         {worst_abs:.3e} kcal/mol/A; relative RMS error {:.3e} (|dg| {:.3e}, |g| {:.3e})",
        sizes[0],
        sizes[1],
        sizes[3],
        norm(&diff) / norm(&df),
        norm(&diff),
        norm(&df)
    );
    for k in 0..6 {
        let (a, b) = (gpu_energies(&em)[k], gpu_energies(&ef)[k]);
        println!(
            "  {:7} metal {a:.9} fast {b:.9} diff {:.3e} (sum of |terms| {:.6e}; f64 table {:.9})",
            ENERGY_NAMES[k],
            a - b,
            check.reference.energy_abs[k],
            check.reference.energies[k]
        );
    }
    // (c1): a second system gives the same bits, and so does a second call.
    let (mut again, _, _) = make(name);
    again.set_metal(true).unwrap();
    again.make_pair_lists(&x);
    let (ea, da) = again.pot_energy(0, &x);
    let bits = |d: &[f64]| d.iter().map(|a| a.to_bits()).collect::<Vec<u64>>();
    assert_eq!(bits(&da), bits(&dm), "{name}: gradient not reproducible");
    assert_eq!(
        bits(&gpu_energies(&ea)),
        bits(&gpu_energies(&em)),
        "{name}: energies not reproducible"
    );
    let repeat = metal.metal_check(&x).unwrap();
    assert_eq!(bits(&repeat.gpu), bits(&check.gpu));
    assert_eq!(bits(&repeat.gpu_energies), bits(&check.gpu_energies));
    // The pass without energy sums (steps whose energies nothing reads)
    // gives the same gradient in bits (docs/metal-12x.md, increment 2).
    assert_eq!(
        bits(&check.gpu_gradient_only),
        bits(&check.gpu),
        "{name}: the gradient-only pass differs from the pass with energies"
    );
    println!("{name}: gradient-only pass equal in bits to the pass with energies");
}

#[test]
fn metal_static_terms_within_the_policy() {
    static_check("thrombin");
    static_check("na_water_geometric_cut");
}

/// Beyond the two systems of the policy: the three-atom solvent kernel
/// (`nonbond_3atomsolvent`, all nine LJ pairs of a water pair), the one
/// remaining parameter path of the GPU kernel, under the same bounds.
#[test]
fn metal_three_atom_solvent_within_the_policy() {
    static_check("na_water_3atom");
}

/// (b): the GPU terms along a Metal trajectory against Q's kernels on the
/// same positions and lists. The production run is not touched between
/// its steps (no diagnostic list build or force call on it, which could
/// hide a skipped rebuild or upload); a separate system rebuilds the lists
/// at the scheduled steps from the recorded positions and evaluates the
/// same positions (review of the metal branch, finding 5).
#[test]
fn metal_terms_along_a_trajectory_within_the_policy() {
    let (mut sys, mut x, mut v) = thrombin();
    let (mut oracle, _, _) = thrombin();
    sys.set_metal(true).unwrap();
    oracle.set_metal(true).unwrap();
    sys.begin_md_run(&mut v);
    sys.temperature(&mut v);
    let nb = sys.nb_cycle;
    let (mut worst, mut worst_abs) = (0.0f64, 0.0f64);
    let mut checked = Vec::new();
    for istep in 0..60 {
        let check = [0, 1, 24, 25, 26, 50, 59].contains(&istep);
        // The oracle's lists are built where the schedule builds them.
        if istep % nb == 0 {
            oracle.make_pair_lists(&x);
        }
        let x_before = x.clone();
        let (e, _) = sys.step(istep, &mut x, &mut v).unwrap();
        if check {
            let c = oracle.metal_check(&x_before).unwrap();
            let label = format!("thrombin step {istep}");
            assert!(
                c.gpu_gradient_only
                    .iter()
                    .zip(&c.gpu)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{label}: the gradient-only pass differs from the pass with energies"
            );
            let (w, a) = within_policy(&label, &c.gpu, c.gpu_energies, &c.cpu, c.cpu_energies, &c);
            worst = worst.max(w);
            worst_abs = worst_abs.max(a);
            // The production step evaluated these positions and lists.
            assert_eq!(
                gpu_energies(&e).map(f64::to_bits),
                c.gpu_energies.map(f64::to_bits),
                "{label}: the step's GPU call saw other positions or lists"
            );
            checked.push(istep);
        }
    }
    println!(
        "thrombin trajectory: steps {checked:?} within the policy; worst ratio to a bound \
         {worst:.4}; largest |dg| {worst_abs:.3e} kcal/mol/A"
    );
}

/// Type-2 LJ pairs (code 2, `[lj2]`): none of the fixtures declares one,
/// so thrombin is given one for its most common solute type pair, with
/// type-2 coefficients distinct from the normal ones. The GPU must stay
/// within the policy, and the change of the CPU energy must be far above
/// the bound (so using the code-1 coefficients would fail). Review of the
/// metal branch, finding 5.
#[test]
fn metal_type2_pairs_within_the_policy() {
    let build = |type2: bool| {
        let meta: Value = serde_json::from_str(
            &std::fs::read_to_string(fixture("solvated/thrombin_relaxed.json")).unwrap(),
        )
        .unwrap();
        let mut top = topology::read(&fixture("solvated/thrombin.top")).unwrap();
        let fep = fep::load(
            &std::fs::read_to_string(fixture("solvated/thrombin_mid.fep")).unwrap(),
            &top,
        )
        .unwrap();
        // The most common solute type.
        let mut counts = std::collections::HashMap::new();
        for &t in &top.iac[..top.nat_solute] {
            *counts.entry(t).or_insert(0usize) += 1;
        }
        let (&t, _) = counts.iter().max_by_key(|&(t, n)| (*n, -*t)).unwrap();
        if type2 {
            top.lj2.push((t, t));
            let a = &mut top.atom_types[t as usize - 1];
            a.avdw[1] = 1.3 * a.avdw[0].max(0.5);
            a.bvdw[1] = 0.7 * a.bvdw[0].max(0.05);
        }
        let inp = input::parse(meta["input"].as_str().unwrap()).unwrap();
        let sys = System::new(&top, Some(&fep), &inp);
        let data = std::fs::read(fixture("solvated/thrombin_relaxed.re")).unwrap();
        let r = restart::Restart::read(&data, top.nat_pro, false).unwrap();
        (sys, r.x)
    };
    let (mut plain, x) = build(false);
    let (mut sys, _) = build(true);
    plain.set_metal(true).unwrap();
    sys.set_metal(true).unwrap();
    plain.make_pair_lists(&x);
    sys.make_pair_lists(&x);
    let (pp, pw, _) = sys.pair_lists();
    let n2 = pp.iter().chain(pw).filter(|p| p.ljcod == 2).count();
    assert!(n2 > 100, "only {n2} type-2 pairs listed");
    let c = sys.metal_check(&x).unwrap();
    let c0 = plain.metal_check(&x).unwrap();
    assert!(
        c.gpu_gradient_only
            .iter()
            .zip(&c.gpu)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "thrombin type 2: the gradient-only pass differs from the pass with energies"
    );
    let (worst, _) = within_policy(
        "thrombin type 2",
        &c.gpu,
        c.gpu_energies,
        &c.cpu,
        c.cpu_energies,
        &c,
    );
    // The type-2 coefficients change the energy far beyond the policy's
    // energy bound for pp vdW.
    let shift = (c.cpu_energies[1] - c0.cpu_energies[1]).abs();
    let bound = 80.0 * U * c.reference.energy_abs[1];
    assert!(
        shift > 1e3 * bound,
        "type-2 change {shift} not above 1000x the bound {bound}"
    );
    println!(
        "thrombin with type-2 pairs: {n2} listed; worst ratio to a bound {worst:.4}; \
         pp vdW change {shift:.3} kcal/mol against a bound of {bound:.2e}"
    );
}

/// Enabling the Metal path between list rebuilds keeps every pair term
/// (the current lists are uploaded first), and a parameter changed
/// through the public fields reaches the GPU at the next force call.
/// Review of the metal branch, finding 2.
#[test]
fn metal_enabled_between_rebuilds_and_after_a_parameter_change() {
    let (mut sys, mut x, mut v) = thrombin();
    let (mut cpu, mut xc, mut vc) = thrombin();
    sys.set_metal(false).unwrap();
    sys.set_fast(true);
    cpu.set_metal(false).unwrap();
    cpu.set_fast(true);
    sys.begin_md_run(&mut v);
    sys.temperature(&mut v);
    cpu.begin_md_run(&mut vc);
    cpu.temperature(&mut vc);
    sys.step(0, &mut x, &mut v).unwrap();
    cpu.step(0, &mut xc, &mut vc).unwrap();
    assert_eq!(x, xc);
    // Step 1 reuses the lists of step 0.
    sys.set_metal(true).unwrap();
    assert!(sys.metal());
    let c = sys.metal_check(&x).unwrap();
    within_policy(
        "enabled at step 1",
        &c.gpu,
        c.gpu_energies,
        &c.cpu,
        c.cpu_energies,
        &c,
    );
    let (em, _) = sys.step(1, &mut x, &mut v).unwrap();
    let (ef, _) = cpu.step(1, &mut xc, &mut vc).unwrap();
    for (k, name) in ENERGY_NAMES.iter().enumerate() {
        let (a, b) = (gpu_energies(&em)[k], gpu_energies(&ef)[k]);
        assert!(
            b != 0.0 && (a - b).abs() <= 1e-2,
            "{name}: metal {a} cpu {b}"
        );
    }
    // The 1-4 scale changed through the public field, without a rebuild.
    sys.sp.el14_scale = 0.0;
    let c = sys.metal_check(&x).unwrap();
    within_policy(
        "1-4 scale 0",
        &c.gpu,
        c.gpu_energies,
        &c.cpu,
        c.cpu_energies,
        &c,
    );
    let before = em.pp_el;
    assert!(
        (c.cpu_energies[0] - before).abs() > 100.0,
        "the 1-4 change had no effect"
    );
}

/// A contact so close that the f32 pair term overflows (0.0005 Å): the
/// GPU result is not finite, and the step uses Q's f64 kernels on the
/// same lists instead, as the CPU fast mode would. Review of the metal
/// branch, finding 4.
/// Review W4 (docs/post-pr23-review.md): leaving the Metal path between
/// two list builds gives the CPU fast mode its compact lists.
#[test]
fn metal_left_between_rebuilds() {
    let (mut sys, x, _) = thrombin();
    let (mut cpu, _, _) = thrombin();
    cpu.set_metal(false).unwrap();
    cpu.set_fast(true);
    cpu.make_pair_lists(&x);
    sys.set_metal(true).unwrap();
    sys.make_pair_lists(&x);
    sys.pot_energy(0, &x);
    sys.set_metal(false).unwrap();
    assert!(sys.fast() && !sys.metal());
    let (ec, dc) = cpu.pot_energy(0, &x);
    let (es, ds) = sys.pot_energy(0, &x);
    assert!(dc.iter().zip(&ds).all(|(a, b)| a.to_bits() == b.to_bits()));
    assert_eq!(gpu_energies(&ec), gpu_energies(&es));
}

#[test]
fn metal_close_contact_falls_back_to_f64() {
    let (mut sys, mut x, _) = thrombin();
    let (mut fast, _, _) = thrombin();
    sys.set_metal(true).unwrap();
    fast.set_metal(false).unwrap();
    fast.set_fast(true);
    sys.make_pair_lists(&x);
    let p = sys.pair_lists().0[0];
    let (i, j) = (p.i(), p.j());
    for c in 0..3 {
        x[3 * j + c] = x[3 * i + c] + if c == 0 { 5e-4 } else { 0.0 };
    }
    // Same lists for both (built before the move), no rebuild at step 1.
    sys.make_pair_lists(&x);
    fast.make_pair_lists(&x);
    let (em, dm) = sys.pot_energy(1, &x);
    let (ef, df) = fast.pot_energy(1, &x);
    let (_, report) = sys.metal_report().unwrap();
    assert!(
        report.contains("recomputed in f64 on the CPU: 1"),
        "no fallback recorded:\n{report}"
    );
    assert!(dm.iter().all(|g| g.is_finite()), "nonfinite gradient");
    for (k, name) in ENERGY_NAMES.iter().enumerate() {
        let (a, b) = (gpu_energies(&em)[k], gpu_energies(&ef)[k]);
        assert!(
            (a - b).abs() <= 1e-9 * (1.0 + b.abs()),
            "{name}: {a} against {b}"
        );
    }
    for k in 0..x.len() {
        assert!(
            (dm[k] - df[k]).abs() <= 1e-9 * (1.0 + df[k].abs()),
            "gradient {k}: {} against {}",
            dm[k],
            df[k]
        );
    }
    println!(
        "close contact {i}-{j} at 5e-4 A: f64 fallback; pp vdW {:.6e} kcal/mol, |g_x({i})| {:.3e}",
        em.pp_vdw,
        dm[3 * i].abs()
    );
}

/// `finish` refuses a gradient buffer of the wrong length instead of
/// returning partial sums. Review of the metal branch, finding 10.
#[test]
#[should_panic(expected = "gradient of the wrong length")]
fn metal_finish_refuses_a_short_gradient() {
    let (sys, x, _) = thrombin();
    let mut gpu = rustfep::metal::MetalPairs::new(&sys.sp, &sys.sv, false, [0.0; 3]).unwrap();
    gpu.submit(&x, true);
    let mut d = vec![0.0; x.len() - 3];
    gpu.finish(&mut d);
}

/// Uniform noise of ±`size` on every coordinate (replica `seed`).
fn perturb(x: &mut [f64], seed: u64, size: f64) {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    for v in x {
        // xorshift64*
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        let r = (s.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64;
        *v += size * (2.0 * r - 1.0);
    }
}

/// (d): slope of `E_pot + E_kin` without a thermostat, Metal against the
/// spread of perturbed CPU fast-mode runs.
#[test]
#[ignore = "long: RUSTFEP_THREADS=4 cargo test --release --features metal --test metal_gate -- --ignored --nocapture"]
fn metal_drift() {
    const STEPS: usize = 5000;
    let run = |metal: bool, seed: u64| {
        let (mut sys, mut x, mut v) = thrombin_with(|text| {
            let new = text.replace(
                "bath_coupling             10.0",
                "bath_coupling             1000000000.0",
            );
            assert_ne!(new, text);
            new
        });
        if metal {
            sys.set_metal(true).unwrap();
        } else {
            sys.set_metal(false).unwrap();
            sys.set_fast(true);
        }
        assert_eq!(sys.metal(), metal);
        if seed > 0 {
            perturb(&mut x, seed, 1e-6);
        }
        sys.begin_md_run(&mut v);
        let t0 = sys.temperature(&mut v).temp;
        let mut total = Vec::with_capacity(STEPS);
        let mut temp = 0.0;
        for istep in 0..STEPS {
            let (e, t) = sys.step(istep, &mut x, &mut v).unwrap();
            total.push(e.totals(&sys.lambdas).potential + t.kinetic);
            temp = t.temp;
        }
        // Least-squares slope against time in ps (1 fs steps).
        let n = STEPS as f64;
        let (tm, em) = ((n - 1.0) / 2.0, total.iter().sum::<f64>() / n);
        let (mut sxy, mut sxx) = (0.0, 0.0);
        for (k, e) in total.iter().enumerate() {
            sxy += (k as f64 - tm) * (e - em);
            sxx += (k as f64 - tm) * (k as f64 - tm);
        }
        let slope = 1000.0 * sxy / sxx;
        println!(
            "{} seed {seed}: slope {slope:9.3} kcal/mol/ps; E_tot {:.2} -> {:.2}; T {t0:.2} -> {temp:.2} K",
            if metal { "metal" } else { "fast " },
            total[0],
            total[STEPS - 1]
        );
        slope
    };
    let cpu: Vec<f64> = (1..=8).map(|s| run(false, s)).collect();
    let metal: Vec<f64> = [0, 1, 2].iter().map(|&s| run(true, s)).collect();
    let lo = cpu.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = cpu.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let w = hi - lo;
    println!(
        "CPU slopes in [{lo:.3}, {hi:.3}] (width {w:.3}); allowed [{:.3}, {:.3}]; Metal {metal:.3?}",
        lo - w,
        hi + w
    );
    for m in metal {
        assert!(
            m >= lo - w && m <= hi + w,
            "Metal slope {m} outside the CPU range"
        );
    }
}

/// One relaxed run as `relaxed_gate` evaluates it: `prepare` sets the
/// start (positions, velocities, system). Returns the intervals outside
/// Q's range, the largest excursion, the run means and the block means
/// (`[block][observable]`). Used by S1, S2 and S3.
type Run = (usize, f64, Vec<f64>, Vec<Vec<f64>>);

fn relaxed_run(
    metal: bool,
    label: &str,
    prepare: impl FnOnce(&mut System, &mut Vec<f64>, &mut Vec<f64>),
) -> Run {
    const BOLTZ_KT: f64 = 0.001986 * 298.0;
    let meta: Value = serde_json::from_str(
        &std::fs::read_to_string(fixture("solvated/thrombin_relaxed.json")).unwrap(),
    )
    .unwrap();
    let steps = meta["steps"].as_u64().unwrap() as usize;
    let block = meta["block"].as_u64().unwrap() as usize;
    let observables: Vec<String> = meta["observables"]
        .as_array()
        .unwrap()
        .iter()
        .map(|o| o.as_str().unwrap().to_string())
        .collect();
    let no = observables.len();
    let nb = steps / block;
    let q_blocks = meta["block_means"].as_array().unwrap();
    let q_runs = meta["run_means"].as_array().unwrap();
    let floor = |obs: &str, mean: f64| match obs {
        "tfree" | "tfree_solute" | "tfree_solvent" => 3e-5 * mean.abs(),
        o if o.starts_with("shell") => 0.02,
        _ => 0.1 * BOLTZ_KT,
    };
    // Excursion beyond Q's range in units of the allowed margin (> 1 fails;
    // a nonfinite value fails).
    let excursion = |obs: &str, ours: f64, qs: &[f64]| {
        let lo = qs.iter().cloned().fold(f64::INFINITY, f64::min);
        let hi = qs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let half = (hi - lo) + floor(obs, ours);
        if !ours.is_finite() || !half.is_finite() {
            f64::INFINITY
        } else if ours < lo {
            (lo - ours) / half
        } else if ours > hi {
            (ours - hi) / half
        } else {
            0.0
        }
    };
    let (mut sys, mut x, mut v) = thrombin();
    if metal {
        sys.set_metal(true).unwrap();
    } else {
        sys.set_metal(false).unwrap();
        sys.set_fast(true);
    }
    assert_eq!(sys.metal(), metal);
    prepare(&mut sys, &mut x, &mut v);
    sys.begin_md_run(&mut v);
    sys.temperature(&mut v);
    let mut series = Vec::with_capacity(steps);
    for istep in 0..steps {
        let (e, t) = sys.step(istep, &mut x, &mut v).unwrap();
        let tot = e.totals(&sys.lambdas);
        let eq = q_state_energies(&e, &sys.lambdas);
        let mut row = vec![
            tot.potential,
            eq[1].total - eq[0].total,
            t.tfree,
            t.tfree_solute,
            t.tfree_solvent,
            e.lrf,
            e.water_pol,
        ];
        row.extend(sys.restraints.shells.iter().map(|s| s.n_insh as f64));
        assert_eq!(row.len(), no);
        series.push(row);
    }
    let mean =
        |rows: &[Vec<f64>], o: usize| rows.iter().map(|r| r[o]).sum::<f64>() / rows.len() as f64;
    let (mut outside, mut worst, mut where_) = (0usize, 0.0f64, String::new());
    let mut blocks = Vec::with_capacity(nb);
    for b in 0..nb {
        let rows = &series[b * block..(b + 1) * block];
        let bm: Vec<f64> = (0..no).map(|o| mean(rows, o)).collect();
        for (o, obs) in observables.iter().enumerate() {
            let qs: Vec<f64> = q_blocks.iter().map(|r| r[b][o].as_f64().unwrap()).collect();
            let e = excursion(obs, bm[o], &qs);
            if e > 1.0 {
                outside += 1;
                where_.push_str(&format!(" block {b} {obs} ({e:.2})"));
            }
            worst = worst.max(e);
        }
        blocks.push(bm);
    }
    let means: Vec<f64> = (0..no).map(|o| mean(&series, o)).collect();
    for (o, obs) in observables.iter().enumerate() {
        let qs: Vec<f64> = q_runs.iter().map(|r| r[o].as_f64().unwrap()).collect();
        let e = excursion(obs, means[o], &qs);
        if e > 1.0 {
            outside += 1;
            where_.push_str(&format!(" whole run {obs} ({e:.2})"));
        }
        worst = worst.max(e);
    }
    println!(
        "{} {label}: {outside} of {} intervals outside; largest excursion {worst:.3};{where_}",
        if metal { "metal" } else { "fast " },
        (nb + 1) * no
    );
    (outside, worst, means, blocks)
}

/// The relaxed fixture's observables and block count.
fn relaxed_meta() -> (Vec<String>, usize, Value) {
    let meta: Value = serde_json::from_str(
        &std::fs::read_to_string(fixture("solvated/thrombin_relaxed.json")).unwrap(),
    )
    .unwrap();
    let observables: Vec<String> = meta["observables"]
        .as_array()
        .unwrap()
        .iter()
        .map(|o| o.as_str().unwrap().to_string())
        .collect();
    let nb = (meta["steps"].as_u64().unwrap() / meta["block"].as_u64().unwrap()) as usize;
    (observables, nb, meta)
}

/// S1 (docs/metal.md): the relaxed gate's rule (`tests/relaxed_gate.rs`)
/// applied to 8 perturbed starts of the CPU fast mode and 8 of the Metal
/// path; the Metal path must show no systematic shift against the fast
/// mode.
#[test]
#[ignore = "long: RUSTFEP_THREADS=4 cargo test --release --features metal --test metal_gate metal_relaxed_replicas -- --ignored --nocapture"]
fn metal_relaxed_replicas() {
    const RUNS: u64 = 8;
    let (observables, nb, meta) = relaxed_meta();
    let q_blocks = meta["block_means"].as_array().unwrap();
    let q_runs = meta["run_means"].as_array().unwrap();
    let solute = observables
        .iter()
        .position(|o| o == "tfree_solute")
        .unwrap();
    let run = |metal: bool, seed: u64| {
        relaxed_run(metal, &format!("seed {seed}"), |_, x, _| {
            perturb(x, seed, 1e-6)
        })
    };
    let fast: Vec<_> = (1..=RUNS).map(|s| run(false, s)).collect();
    let metal: Vec<_> = (1..=RUNS).map(|s| run(true, s)).collect();
    let failing = |runs: &[Run]| runs.iter().filter(|r| r.0 > 0).count();
    let stats = |runs: &[Run], o: usize| {
        let n = runs.len() as f64;
        let m = runs.iter().map(|r| r.2[o]).sum::<f64>() / n;
        let var = runs.iter().map(|r| (r.2[o] - m).powi(2)).sum::<f64>() / (n - 1.0);
        (m, var.sqrt())
    };
    println!(
        "runs with an interval outside: fast {} of {RUNS}, metal {} of {RUNS}",
        failing(&fast),
        failing(&metal)
    );
    let mut ok = failing(&metal) <= failing(&fast) + 2;
    for (o, obs) in observables.iter().enumerate() {
        let ((mf, sf), (mm, sm)) = (stats(&fast, o), stats(&metal, o));
        let bound = 3.0 * (sf * sf / RUNS as f64 + sm * sm / RUNS as f64).sqrt();
        let pass = (mm - mf).abs() <= bound;
        ok &= pass;
        let qs: Vec<f64> = q_runs.iter().map(|r| r[o].as_f64().unwrap()).collect();
        let qm = qs.iter().sum::<f64>() / qs.len() as f64;
        println!(
            "{obs:14} run means: fast {mf:.4} ± {sf:.4}, metal {mm:.4} ± {sm:.4}, Q {qm:.4}; \
             |diff| {:.4} <= {bound:.4}: {pass}",
            (mm - mf).abs()
        );
    }
    assert!(
        ok,
        "S1: the Metal path differs systematically from the fast mode"
    );
    // S2: the solute temperature block by block (block 9 is the interval
    // that failed criterion (e)).
    let block_stats = |runs: &[Run], b: usize| {
        let n = runs.len() as f64;
        let m = runs.iter().map(|r| r.3[b][solute]).sum::<f64>() / n;
        let var = runs
            .iter()
            .map(|r| (r.3[b][solute] - m).powi(2))
            .sum::<f64>()
            / (n - 1.0);
        (m, var.sqrt())
    };
    for (name, runs) in [("fast ", &fast), ("metal", &metal)] {
        let values: Vec<String> = runs
            .iter()
            .map(|r| format!("{:.3}", r.3[9][solute]))
            .collect();
        println!(
            "S2 block 9 tfree_solute, {name} seeds 1-8: {}",
            values.join(" ")
        );
    }
    let mut shifted = Vec::new();
    for b in 0..nb {
        let ((mf, sf), (mm, sm)) = (block_stats(&fast, b), block_stats(&metal, b));
        let bound = 3.0 * (sf * sf / RUNS as f64 + sm * sm / RUNS as f64).sqrt();
        let qs: Vec<f64> = q_blocks
            .iter()
            .map(|r| r[b][solute].as_f64().unwrap())
            .collect();
        let qm = qs.iter().sum::<f64>() / qs.len() as f64;
        let shift = (mm - mf).abs() > bound;
        if shift {
            shifted.push(b);
        }
        println!(
            "S2 block {b:2} tfree_solute: fast {mf:.3} ± {sf:.3}, metal {mm:.3} ± {sm:.3}, Q {qm:.3}; \
             |diff| {:.3} vs {bound:.3}{}",
            (mm - mf).abs(),
            if shift { "  SHIFT" } else { "" }
        );
    }
    let late = shifted.iter().filter(|&&b| b >= 3).count();
    println!("S2 blocks with a shift: {shifted:?}; of the decorrelated blocks 3-19: {late}");
    assert!(
        !shifted.contains(&9) && late <= 1,
        "S2: block-level shift of the solute temperature"
    );
}

/// S3 (docs/metal.md, written before its run): the 16 perturbed starts of
/// Q's own reference runs (`build/qdyn/runs/relaxed_starts/run1..16.re`,
/// made by `scripts/reference/qdyn_reference.py`: velocities with relative
/// normal noise of 1e-6), each run by the CPU fast mode and the Metal path
/// (order alternating by start), 5,000 steps, evaluated by the gate's rule
/// against Q's 17 runs. Paired by start. Rules (fixed before the run):
/// (i) Metal runs with an interval outside ≤ fast-mode runs with one + 2;
/// (ii) for each of the 10 observables, the mean paired difference of the
/// run means satisfies |d̄| ≤ 3·s_d/√16; (iii) `tfree_solute` per block,
/// the same paired rule: a shift in block 9, or in more than 1 of the
/// decorrelated blocks 3–19, is a block-level shift.
#[test]
#[ignore = "long: RUSTFEP_THREADS=4 cargo test --release --features metal --test metal_gate metal_relaxed_matched_starts -- --ignored --nocapture"]
fn metal_relaxed_matched_starts() {
    const STARTS: usize = 16;
    let (observables, nb, meta) = relaxed_meta();
    let q_blocks = meta["block_means"].as_array().unwrap();
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../build/qdyn/runs/relaxed_starts");
    let solute = observables
        .iter()
        .position(|o| o == "tfree_solute")
        .unwrap();
    let start = |k: usize| {
        let path = dir.join(format!("run{k}.re"));
        let data = std::fs::read(&path).unwrap_or_else(|e| {
            panic!(
                "{}: {e} (scripts/reference/qdyn_reference.py makes it)",
                path.display()
            )
        });
        move |sys: &mut System, x: &mut Vec<f64>, v: &mut Vec<f64>| {
            let r = restart::Restart::read(&data, x.len() / 3, false).unwrap();
            let n = sys.restraints.shells.len();
            if let Some(t) = r.theta_corr(n).unwrap() {
                for (s, t) in sys.restraints.shells.iter_mut().zip(t) {
                    s.theta_corr = t;
                }
            }
            (*x, *v) = (r.x, r.v);
        }
    };
    let (mut fast, mut metal) = (Vec::new(), Vec::new());
    for k in 1..=STARTS {
        let label = format!("start {k}");
        if k % 2 == 1 {
            metal.push(relaxed_run(true, &label, start(k)));
            fast.push(relaxed_run(false, &label, start(k)));
        } else {
            fast.push(relaxed_run(false, &label, start(k)));
            metal.push(relaxed_run(true, &label, start(k)));
        }
    }
    let failing = |runs: &[Run]| runs.iter().filter(|r| r.0 > 0).count();
    let (nf, nm) = (failing(&fast), failing(&metal));
    println!("S3 runs with an interval outside: fast {nf} of {STARTS}, metal {nm} of {STARTS}");
    let mut ok = nm <= nf + 2;
    // Paired rule: mean difference within 3 standard errors of the mean.
    let paired = |d: &[f64]| {
        let n = d.len() as f64;
        let m = d.iter().sum::<f64>() / n;
        let sd = (d.iter().map(|v| (v - m).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
        (m, sd, 3.0 * sd / n.sqrt())
    };
    for (o, obs) in observables.iter().enumerate() {
        let d: Vec<f64> = (0..STARTS).map(|k| metal[k].2[o] - fast[k].2[o]).collect();
        let (m, sd, bound) = paired(&d);
        let pass = m.abs() <= bound;
        ok &= pass;
        println!(
            "S3 {obs:14} run means, metal - fast: {m:+.4} (SD {sd:.4}); |d| <= {bound:.4}: {pass}"
        );
    }
    let mut shifted = Vec::new();
    for b in 0..nb {
        let d: Vec<f64> = (0..STARTS)
            .map(|k| metal[k].3[b][solute] - fast[k].3[b][solute])
            .collect();
        let (m, sd, bound) = paired(&d);
        let qs: Vec<f64> = q_blocks
            .iter()
            .map(|r| r[b][solute].as_f64().unwrap())
            .collect();
        let mean = |runs: &[Run]| runs.iter().map(|r| r.3[b][solute]).sum::<f64>() / STARTS as f64;
        let shift = m.abs() > bound;
        if shift {
            shifted.push(b);
        }
        println!(
            "S3 block {b:2} tfree_solute: fast {:.3}, metal {:.3}, Q {:.3}; d {m:+.3} (SD {sd:.3}) vs {bound:.3}{}",
            mean(&fast),
            mean(&metal),
            qs.iter().sum::<f64>() / qs.len() as f64,
            if shift { "  SHIFT" } else { "" }
        );
    }
    let late = shifted.iter().filter(|&&b| b >= 3).count();
    println!("S3 blocks with a shift: {shifted:?}; of the decorrelated blocks 3-19: {late}");
    ok &= !shifted.contains(&9) && late <= 1;
    assert!(
        ok,
        "S3: the Metal path differs from the fast mode on Q's starts"
    );
}

/// Builds system L (`gapsys == false`) or G (`gapsys == true`) from the
/// relaxed thrombin fixture with the benchmark campaign's output/energy
/// intervals (`scripts/bench/metal_systems.py`: `output 25`, `energy 10`).
fn benchmark_thrombin(
    gapsys: bool,
    steps: usize,
) -> (System, input::QdynInput, Vec<f64>, Vec<f64>) {
    let meta: Value = serde_json::from_str(
        &std::fs::read_to_string(fixture("solvated/thrombin_relaxed.json")).unwrap(),
    )
    .unwrap();
    let top = topology::read(&fixture("solvated/thrombin.top")).unwrap();
    let mut fep_text = std::fs::read_to_string(fixture("solvated/thrombin_mid.fep")).unwrap();
    if gapsys {
        let flag = "softcore_use_max_potential on";
        assert_eq!(fep_text.matches(flag).count(), 1);
        fep_text = fep_text.replace(
            flag,
            "softcore_method GAPSYS\nsoftcore_use_max_potential off",
        );
        let (head, rest) = fep_text.split_once("[softcore]\n").unwrap();
        let (body, tail) = rest.split_once("[change_atoms]").unwrap();
        let mut lines = Vec::new();
        for line in body.lines() {
            let p: Vec<&str> = line.split_whitespace().collect();
            if p.len() == 3 {
                let on0 = usize::from(p[2].parse::<f64>().unwrap() != 0.0);
                let on1 = usize::from(p[1].parse::<f64>().unwrap() != 0.0);
                lines.push(format!("{:<12} {on0} {on1}", p[0]));
            } else {
                lines.push(line.to_string());
            }
        }
        fep_text = format!(
            "{head}[softcore]\n{}\n[change_atoms]{tail}",
            lines.join("\n")
        );
    }
    let fep_parsed = fep::load(&fep_text, &top).unwrap();

    let mut text = meta["input"].as_str().unwrap().to_string();
    let mut sub = |old: &str, new: &str| {
        assert_eq!(text.matches(old).count(), 1, "missing {old:?}");
        text = text.replace(old, new);
    };
    sub(
        "steps                     5001",
        &format!("steps                     {steps}"),
    );
    sub(
        "output                    1\n",
        "output                    25\n",
    );
    sub(
        "energy                    0",
        "energy                    10",
    );
    sub(
        "trajectory                0",
        "trajectory                100",
    );
    sub(
        "final                     final.re",
        "final                     final.re\nenergy                    run.en\ntrajectory                run.dcd",
    );
    if gapsys {
        sub(
            "stepsize                  1.0",
            "stepsize                  2.0",
        );
        sub(
            "shake_solvent             on",
            "constrain_solvent         on",
        );
        sub(
            "shake_hydrogens           off",
            "constrain_hydrogens       on",
        );
        sub(
            "shake_solute              off",
            "constraint_algorithm      LINCS SETTLE\nconstrain_solute          off",
        );
        sub(
            "[lambdas]\n0.500 0.500\n",
            "[lambdas]\n0.500 0.500\n\n[foreign_lambdas]\n0.408\n0.500\n0.592\n",
        );
    }
    let inp = input::parse(&text).unwrap();
    let mut sys = System::new(&top, Some(&fep_parsed), &inp);
    let data = std::fs::read(fixture("solvated/thrombin_relaxed.re")).unwrap();
    let mut r = restart::Restart::read(&data, top.nat_pro, false).unwrap();
    let n = sys.restraints.shells.len();
    if let Some(t) = r.theta_corr(n).unwrap() {
        for (s, t) in sys.restraints.shells.iter_mut().zip(t) {
            s.theta_corr = t;
        }
    }
    if gapsys {
        sys.project_initial(&mut r.x).unwrap();
    }
    (sys, inp, r.x, r.v)
}

fn all_energy_bits(e: &Energies, lambdas: &[f64]) -> Vec<u64> {
    let mut v = vec![
        e.pp_el,
        e.pp_vdw,
        e.pw_el,
        e.pw_vdw,
        e.ww_el,
        e.ww_vdw,
        e.lrf,
        e.bond,
        e.angle,
        e.torsion,
        e.improper,
        e.w_bond,
        e.w_angle,
        e.w_torsion,
        e.w_improper,
        e.fix,
        e.shell,
        e.radial,
        e.water_pol,
        e.restraints.protein,
        e.totals(lambdas).potential,
    ];
    v.extend(&e.restraints.states);
    for q in &e.q {
        v.extend([q.qq_el, q.qq_vdw, q.qp_el, q.qp_vdw]);
    }
    for &(el, vdw) in &e.qw {
        v.extend([el, vdw]);
    }
    for qb in &e.q_bonded {
        v.extend(qb);
    }
    v.extend(&e.born);
    for s in q_state_energies(e, lambdas) {
        v.push(s.total);
    }
    for o in &e.offd {
        v.extend([o.hij, o.rkl]);
    }
    if let Some(fw) = &e.foreign {
        v.extend(fw.source);
        v.extend(&fw.work);
        if let Some(m) = fw.max_difference {
            v.push(m);
        }
    }
    v.into_iter().map(f64::to_bits).collect()
}

fn temp_bits(t: &rustfep::md::Temperatures) -> [u64; 9] {
    [
        t.temp,
        t.tfree,
        t.tfree_solute,
        t.tfree_solvent,
        t.kinetic,
        t.kinetic_free,
        t.texcl,
        t.tscale_solute,
        t.tscale_solvent,
    ]
    .map(f64::to_bits)
}

/// I2.b (`docs/metal-12x.md`): G and L over 60 steps (list rebuilds at 0, 25,
/// 50), once with every step observed and once with the driver's pattern
/// (`qdyn.rs` ~663–680): final positions and velocities equal in bits, and
/// every energy of every observed step equal in bits.
#[test]
fn metal_unobserved_steps_match_observed_in_bits() {
    const STEPS: usize = 60;
    for (name, gapsys) in [("L", false), ("G", true)] {
        let (mut sys_all, inp, mut x_all, mut v_all) = benchmark_thrombin(gapsys, STEPS);
        let (mut sys_drv, _, mut x_drv, mut v_drv) = benchmark_thrombin(gapsys, STEPS);
        sys_all.set_metal(true).unwrap();
        sys_drv.set_metal(true).unwrap();
        sys_all.begin_md_run(&mut v_all);
        sys_all.temperature(&mut v_all);
        sys_drv.begin_md_run(&mut v_drv);
        sys_drv.temperature(&mut v_drv);

        let (mut n_obs, mut n_unobs) = (0usize, 0usize);
        for istep in 0..STEPS {
            let (e_all, t_all) = sys_all.step(istep, &mut x_all, &mut v_all).unwrap();
            let log_block = rustfep::qgpu_log::wants_block(istep, inp.iout_cycle);
            let sample =
                inp.iene_cycle > 0 && istep > 0 && istep.is_multiple_of(inp.iene_cycle as usize);
            let volume = sys_drv.volume_step(istep);
            let t_drv = if log_block || sample || volume {
                let (e_drv, t) = sys_drv.step(istep, &mut x_drv, &mut v_drv).unwrap();
                assert_eq!(
                    all_energy_bits(&e_drv, &sys_drv.lambdas),
                    all_energy_bits(&e_all, &sys_all.lambdas),
                    "I2.b {name} step {istep}: observed energies differ from all-observed run"
                );
                n_obs += 1;
                t
            } else {
                n_unobs += 1;
                sys_drv
                    .step_unobserved(istep, &mut x_drv, &mut v_drv)
                    .unwrap()
            };
            assert_eq!(
                temp_bits(&t_drv),
                temp_bits(&t_all),
                "I2.b {name} step {istep}: temperatures differ"
            );
        }
        assert!(
            n_obs > 0 && n_unobs > 0,
            "I2.b {name}: expected both observed ({n_obs}) and unobserved ({n_unobs}) steps"
        );
        assert_eq!(
            x_drv.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            x_all.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "I2.b {name}: final positions differ"
        );
        assert_eq!(
            v_drv.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            v_all.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "I2.b {name}: final velocities differ"
        );
        assert_eq!(
            sys_drv.last_grms.to_bits(),
            sys_all.last_grms.to_bits(),
            "I2.b {name}: final grms differs"
        );
        let (_, rep_all) = sys_all.metal_report().unwrap();
        let (_, rep_drv) = sys_drv.metal_report().unwrap();
        assert!(
            rep_all.contains(&format!("{STEPS} force calls (0 gradient-only)")),
            "I2.b {name}: all-observed run used gradient-only pass:\n{rep_all}"
        );
        assert!(
            rep_drv.contains(&format!("{STEPS} force calls ({n_unobs} gradient-only)")),
            "I2.b {name}: driver run did not use gradient-only pass on unobserved steps:\n{rep_drv}"
        );
        println!(
            "I2.b {name}: {STEPS} steps ({n_obs} observed, {n_unobs} unobserved): \
             positions, velocities and observed energies equal in bits"
        );
    }
}

/// I2.c (`docs/metal-12x.md`, P7): a nonfinite GPU gradient on an unobserved
/// step (gradient-only kernel) is detected and recomputed in f64 on the CPU.
#[test]
fn metal_unobserved_close_contact_falls_back_to_f64() {
    let (mut sys, _, mut xm, mut vm) = benchmark_thrombin(false, 60);
    let (mut fast, _, mut xf, mut vf) = benchmark_thrombin(false, 60);
    sys.set_metal(true).unwrap();
    fast.set_metal(false).unwrap();
    fast.set_fast(true);
    sys.make_pair_lists(&xm);
    let p = sys.pair_lists().0[0];
    let (i, j) = (p.i(), p.j());
    for c in 0..3 {
        let v = xm[3 * i + c] + if c == 0 { 5e-4 } else { 0.0 };
        xm[3 * j + c] = v;
        xf[3 * j + c] = v;
    }
    sys.make_pair_lists(&xm);
    fast.make_pair_lists(&xf);
    sys.begin_md_run(&mut vm);
    sys.temperature(&mut vm);
    fast.begin_md_run(&mut vf);
    fast.temperature(&mut vf);

    // Step 1 is unobserved (not a multiple of nb_cycle=25, iout_cycle=25, or iene_cycle=10).
    let tm = sys.step_unobserved(1, &mut xm, &mut vm).unwrap();
    let (_, tf) = fast.step(1, &mut xf, &mut vf).unwrap();
    let (_, report) = sys.metal_report().unwrap();
    assert!(
        report.contains("1 force calls (1 gradient-only)"),
        "I2.c: unobserved step did not run gradient-only pass:\n{report}"
    );
    assert!(
        report.contains("recomputed in f64 on the CPU: 1"),
        "I2.c: nonfinite GPU gradient fallback not recorded:\n{report}"
    );
    assert!(
        xm.iter().all(|v| v.is_finite())
            && vm.iter().all(|v| v.is_finite())
            && sys.last_grms.is_finite()
            && tm.tfree.is_finite(),
        "I2.c: nonfinite state after f64 fallback"
    );
    assert!(
        (sys.last_grms - fast.last_grms).abs() <= 1e-9 * (1.0 + fast.last_grms.abs()),
        "I2.c: grms {} against {}",
        sys.last_grms,
        fast.last_grms
    );
    for k in 0..xm.len() {
        assert!(
            (xm[k] - xf[k]).abs() <= 1e-9 * (1.0 + xf[k].abs()),
            "I2.c: position {k}: {} against {}",
            xm[k],
            xf[k]
        );
        assert!(
            (vm[k] - vf[k]).abs() <= 1e-9 * (1.0 + vf[k].abs()),
            "I2.c: velocity {k}: {} against {}",
            vm[k],
            vf[k]
        );
    }
    assert!(
        (tm.tfree - tf.tfree).abs() <= 1e-9 * (1.0 + tf.tfree.abs()),
        "I2.c: tfree {} against {}",
        tm.tfree,
        tf.tfree
    );
    println!(
        "I2.c unobserved close contact {i}-{j} at 5e-4 A: gradient-only fallback \
         recomputed in f64; grms {:.3e}",
        sys.last_grms
    );
}
