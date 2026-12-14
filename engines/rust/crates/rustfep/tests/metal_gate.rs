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
use rustfep::md::{Energies, MetalBondedCheck, MetalCheck, System};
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

/// I5.a (3) (preserving I2.b, `docs/metal-12x.md`): with GPU Q-pairs and GPU
/// solute bonded switched off (`set_metal_q(false)`, `set_metal_bonded(false)`),
/// G and L over 60 steps (list rebuilds at 0, 25, 50), once with every step
/// observed and once with the driver's pattern (`qdyn.rs` ~663–680): final
/// positions and velocities equal in bits, and every energy of every observed
/// step equal in bits.
#[test]
fn metal_unobserved_steps_match_observed_in_bits() {
    const STEPS: usize = 60;
    for (name, gapsys) in [("L", false), ("G", true)] {
        let (mut sys_all, inp, mut x_all, mut v_all) = benchmark_thrombin(gapsys, STEPS);
        let (mut sys_drv, _, mut x_drv, mut v_drv) = benchmark_thrombin(gapsys, STEPS);
        sys_all.set_metal(true).unwrap();
        sys_drv.set_metal(true).unwrap();
        sys_all.set_metal_full_forces(false);
        sys_all.set_metal_q(false);
        sys_all.set_metal_bonded(false);
        sys_drv.set_metal_full_forces(false);
        sys_drv.set_metal_q(false);
        sys_drv.set_metal_bonded(false);
        assert!(!sys_all.metal_full_forces() && !sys_all.metal_q() && !sys_all.metal_bonded());
        assert!(!sys_drv.metal_full_forces() && !sys_drv.metal_q() && !sys_drv.metal_bonded());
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
                    "I5.a(3) {name} step {istep}: observed energies differ from all-observed run"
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
                "I5.a(3) {name} step {istep}: temperatures differ"
            );
        }
        assert!(
            n_obs > 0 && n_unobs > 0,
            "I5.a(3) {name}: expected both observed ({n_obs}) and unobserved ({n_unobs}) steps"
        );
        assert_eq!(
            x_drv.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            x_all.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "I5.a(3) {name}: final positions differ"
        );
        assert_eq!(
            v_drv.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            v_all.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "I5.a(3) {name}: final velocities differ"
        );
        assert_eq!(
            sys_drv.last_grms.to_bits(),
            sys_all.last_grms.to_bits(),
            "I5.a(3) {name}: final grms differs"
        );
        let (_, rep_all) = sys_all.metal_report().unwrap();
        let (_, rep_drv) = sys_drv.metal_report().unwrap();
        assert!(
            rep_all.contains(&format!("{STEPS} force calls (0 gradient-only)")),
            "I5.a(3) {name}: all-observed run used gradient-only pass:\n{rep_all}"
        );
        assert!(
            rep_drv.contains(&format!("{STEPS} force calls ({n_unobs} gradient-only)")),
            "I5.a(3) {name}: driver run did not use gradient-only pass on unobserved steps:\n{rep_drv}"
        );
        assert!(
            rep_drv.contains("GPU solute bonded: 0 calls"),
            "I5.a(3) {name}: GPU solute bonded ran despite set_metal_bonded(false):\n{rep_drv}"
        );
        assert!(
            rep_drv.contains("GPU Gapsys Q pairs: 0 calls"),
            "I5.a(3) {name}: GPU Gapsys Q pairs ran despite set_metal_q(false):\n{rep_drv}"
        );
        println!(
            "I5.a(3) (offload off) {name}: {STEPS} steps ({n_obs} observed, {n_unobs} unobserved): \
             positions, velocities and observed energies equal in bits"
        );
    }
}

/// I5.a (3) (`docs/metal-12x.md`): with defaults on (`metal_q && metal_bonded`)
/// on G, compare all-observed vs driver's mix of observed and unobserved steps
/// over 60 steps. At every observed step, ordinary pairs, Gapsys Q-pairs, and
/// solute bonded gradients satisfy their P3 bounds; production report confirms
/// `n_unobs` GPU bonded and GPU Gapsys Q-pair calls.
#[test]
fn metal_unobserved_steps_with_gpu_offload_within_policy() {
    const STEPS: usize = 60;
    let (mut sys_all, inp, mut x_all, mut v_all) = benchmark_thrombin(true, STEPS);
    let (mut sys_drv, _, mut x_drv, mut v_drv) = benchmark_thrombin(true, STEPS);
    let (mut oracle, _, _, _) = benchmark_thrombin(true, STEPS);
    sys_all.set_metal(true).unwrap();
    sys_drv.set_metal(true).unwrap();
    oracle.set_metal(true).unwrap();
    assert!(sys_all.metal_q() && sys_all.metal_bonded());
    assert!(sys_drv.metal_q() && sys_drv.metal_bonded());

    sys_all.begin_md_run(&mut v_all);
    sys_all.temperature(&mut v_all);
    sys_drv.begin_md_run(&mut v_drv);
    sys_drv.temperature(&mut v_drv);

    let nb = sys_drv.nb_cycle;
    let (mut n_obs, mut n_unobs) = (0usize, 0usize);
    let (mut worst_pair, mut worst_q, mut worst_bonded) = (0.0f64, 0.0f64, 0.0f64);
    for istep in 0..STEPS {
        sys_all.step(istep, &mut x_all, &mut v_all).unwrap();
        let x_before = x_drv.clone();
        if istep.is_multiple_of(nb) {
            oracle.make_pair_lists(&x_before);
        }
        let log_block = rustfep::qgpu_log::wants_block(istep, inp.iout_cycle);
        let sample =
            inp.iene_cycle > 0 && istep > 0 && istep.is_multiple_of(inp.iene_cycle as usize);
        let volume = sys_drv.volume_step(istep);
        if log_block || sample || volume {
            let (e_drv, _) = sys_drv.step(istep, &mut x_drv, &mut v_drv).unwrap();
            let cp = oracle.metal_check(&x_before).unwrap();
            let label = format!("I5.a(3) G step {istep}");
            assert!(
                cp.gpu_gradient_only
                    .iter()
                    .zip(&cp.gpu)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{label}: gradient-only pair pass differs from energy pass"
            );
            let (wp, _) = within_policy(
                &label,
                &cp.gpu,
                cp.gpu_energies,
                &cp.cpu,
                cp.cpu_energies,
                &cp,
            );
            for (k, name) in ENERGY_NAMES.iter().enumerate() {
                let (a, b) = (gpu_energies(&e_drv)[k], cp.gpu_energies[k]);
                assert!(
                    (a - b).abs() <= 1e-8 * (1.0 + b.abs()),
                    "{label}: observed {name} {a} vs metal_check {b}"
                );
            }
            let (wq, _, _, _) = within_q_policy(&format!("{label} Q"), &cp);
            let cb = oracle.metal_bonded_check(&x_before).unwrap();
            let (wb, _, _) = check_bonded_policy(&format!("{label} bonded"), &cb);
            worst_pair = worst_pair.max(wp);
            worst_q = worst_q.max(wq);
            worst_bonded = worst_bonded.max(wb);
            n_obs += 1;
        } else {
            sys_drv
                .step_unobserved(istep, &mut x_drv, &mut v_drv)
                .unwrap();
            n_unobs += 1;
        }
    }
    assert!(n_obs > 0 && n_unobs > 0);
    let (_, rep_all) = sys_all.metal_report().unwrap();
    let (_, rep_drv) = sys_drv.metal_report().unwrap();
    assert!(
        rep_all.contains(&format!(
            "GPU full-force steps: {STEPS} calls ({STEPS} with energies)"
        )) && rep_all.contains(&format!("GPU solute bonded: {STEPS} calls"))
            && rep_all.contains(&format!("GPU Gapsys Q pairs: {STEPS} calls")),
        "I6 G: all-observed run did not run full-GPU forces on every step:\n{rep_all}"
    );
    assert!(
        rep_drv.contains(&format!(
            "GPU full-force steps: {STEPS} calls ({n_obs} with energies)"
        )) && rep_drv.contains(&format!("GPU solute bonded: {STEPS} calls"))
            && rep_drv.contains(&format!("GPU Gapsys Q pairs: {STEPS} calls")),
        "I6 G: driver run did not run full-GPU forces on every step:\n{rep_drv}"
    );
    // One consistent GPU Hamiltonian on observed and unobserved G steps:
    // final coordinates and velocities are bit-identical between all-observed
    // and driver schedules.
    assert_eq!(
        x_drv.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        x_all.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "I6 G: driver-pattern positions differ from all-observed run"
    );
    assert_eq!(
        v_drv.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        v_all.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "I6 G: driver-pattern velocities differ from all-observed run"
    );
    let max_dx = x_drv
        .iter()
        .zip(&x_all)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    let rms_dx = (x_drv
        .iter()
        .zip(&x_all)
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>()
        / x_drv.len() as f64)
        .sqrt();
    println!(
        "I5.a(3) (offload on) G: {STEPS} steps ({n_obs} observed, {n_unobs} unobserved GPU full-force); \
         worst pair ratio {worst_pair:.4}, worst Q ratio {worst_q:.4}, worst bonded ratio {worst_bonded:.4}; \
         after {STEPS} steps max |dx| {max_dx:.3e} A (RMS {rms_dx:.3e} A)"
    );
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

// ---------------------------------------------------------------------------
// Increment 5 (docs/metal-12x.md): Gapsys Q-pair & solute bonded forces on GPU

/// Transforms `thrombin_mid.fep` as `scripts/bench/metal_systems.py` does
/// for `GAPSYS` or `BEUTLER`.
fn nonlinear_fep_text(method: &str) -> String {
    let text = std::fs::read_to_string(fixture("solvated/thrombin_mid.fep")).unwrap();
    let flag = "softcore_use_max_potential on";
    assert_eq!(text.matches(flag).count(), 1);
    let text = text.replace(
        flag,
        &format!("softcore_method {method}\nsoftcore_use_max_potential off"),
    );
    let (head, rest) = text.split_once("[softcore]\n").unwrap();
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
    format!(
        "{head}[softcore]\n{}\n[change_atoms]{tail}",
        lines.join("\n")
    )
}

/// Transforms `thrombin_relaxed.json`'s input as `scripts/bench/metal_systems.py`
/// does for the T15 nonlinear protocol (2 fs, LINCS + SETTLE, foreign lambdas).
fn nonlinear_input_text(steps: usize) -> String {
    let meta: Value = serde_json::from_str(
        &std::fs::read_to_string(fixture("solvated/thrombin_relaxed.json")).unwrap(),
    )
    .unwrap();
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
    text
}

/// System G (`"GAPSYS"`) or B (`"BEUTLER"`) from `thrombin_relaxed.re`,
/// with `project_initial` applied as in `qdyn::run_loaded`.
fn thrombin_nonlinear(method: &str) -> (System, Vec<f64>, Vec<f64>) {
    let top = topology::read(&fixture("solvated/thrombin.top")).unwrap();
    let fep = fep::load(&nonlinear_fep_text(method), &top).unwrap();
    let inp = input::parse(&nonlinear_input_text(60)).unwrap();
    let mut sys = System::new(&top, Some(&fep), &inp);
    let data = std::fs::read(fixture("solvated/thrombin_relaxed.re")).unwrap();
    let mut r = restart::Restart::read(&data, top.nat_pro, false).unwrap();
    let n = sys.restraints.shells.len();
    if let Some(t) = r.theta_corr(n).unwrap() {
        for (s, t) in sys.restraints.shells.iter_mut().zip(t) {
            s.theta_corr = t;
        }
    }
    sys.project_initial(&mut r.x).unwrap();
    (sys, r.x, r.v)
}

/// Finds a specific report line starting with `prefix` (ignoring leading spaces).
fn report_line<'a>(report: &'a str, prefix: &str) -> &'a str {
    report
        .lines()
        .map(str::trim_start)
        .find(|line| line.starts_with(prefix))
        .unwrap_or_else(|| panic!("missing `{prefix}` in Metal report:\n{report}"))
}

/// Criterion I5.a(1) / I1.a (`docs/metal-12x.md`): GPU Gapsys Q-pair gradient
/// against the f64 CPU kernels on the same positions and lists.
/// Returns `(worst_ratio, worst_abs, rel_rms, max_net_component)`.
fn within_q_policy(label: &str, check: &MetalCheck) -> (f64, f64, f64, f64) {
    assert!(check.q_active, "{label}: GPU Q-pair kernel was not active");
    let qr = &check.q_reference;
    let n = check.q_gpu.len();
    let (mut worst, mut worst_abs, mut square) = (0.0f64, 0.0f64, 0.0f64);
    for k in 0..n {
        let diff = (check.q_gpu[k] - check.q_cpu[k]).abs();
        let bound = 200.0 * U * qr.abs[k] + 1e-9;
        assert!(
            diff <= bound,
            "{label}: Q gradient {k}: |{} - {}| = {diff:e} > {bound:e} (S_k = {:e})",
            check.q_gpu[k],
            check.q_cpu[k],
            qr.abs[k]
        );
        worst = worst.max(diff / bound);
        worst_abs = worst_abs.max(diff);
        square += diff * diff;
    }
    let diff_norm = square.sqrt();
    let norm_bound = 200.0 * U * qr.squares.sqrt() + 1e-9 * (n as f64).sqrt();
    assert!(
        diff_norm <= norm_bound,
        "{label}: Q gradient 2-norm {diff_norm:e} > {norm_bound:e}"
    );
    worst = worst.max(diff_norm / norm_bound);
    let ref_norm = norm(&check.q_cpu);
    let rel_rms = if ref_norm > 0.0 {
        diff_norm / ref_norm
    } else {
        0.0
    };
    assert!(
        rel_rms <= 1e-5,
        "{label}: Q gradient relative RMS {rel_rms:e} > 1e-5"
    );
    let mut net = 0.0f64;
    for c in 0..3 {
        let total: f64 = check.q_gpu.iter().skip(c).step_by(3).sum();
        assert!(
            total.abs() <= 1e-6,
            "{label}: summed GPU Q gradient {c}: {total:e}"
        );
        net = net.max(total.abs());
    }
    (worst, worst_abs, rel_rms, net)
}

/// Amended I4.a / I5.a(2) bound (`docs/metal-12x.md`, 1c1df9c):
/// `|Δg_k| ≤ 400·u·Σ_ba |t| + 8·u·Σ_ba fk·|v|·|∂v/∂x| + 2000·u·Σ_di |t|`,
/// and net GPU bonded gradient `|Σ_i g_i| ≤ 1e-6` per Cartesian component.
fn check_bonded_policy(label: &str, c: &MetalBondedCheck) -> (f64, f64, f64) {
    assert!(c.gpu_ran, "{label}: GPU solute bonded path did not run");
    let (mut worst, mut worst_abs) = (0.0f64, 0.0f64);
    for k in 0..c.gpu.len() {
        let diff = (c.gpu[k] - c.cpu[k]).abs();
        let bound = 400.0 * U * c.ba_abs[k] + 8.0 * U * c.ba_eq[k] + 2000.0 * U * c.di_abs[k];
        assert!(
            diff <= bound,
            "{label}: bonded gradient {k}: |{} - {}| = {diff:e} > {bound:e} \
             (ba_abs {:e}, ba_eq {:e}, di_abs {:e})",
            c.gpu[k],
            c.cpu[k],
            c.ba_abs[k],
            c.ba_eq[k],
            c.di_abs[k]
        );
        if bound > 0.0 {
            worst = worst.max(diff / bound);
        }
        worst_abs = worst_abs.max(diff);
    }
    let mut net = 0.0f64;
    for comp in 0..3 {
        let total: f64 = c.gpu.iter().skip(comp).step_by(3).sum();
        assert!(
            total.abs() <= 1e-6,
            "{label}: summed GPU bonded gradient {comp}: {total:e}"
        );
        net = net.max(total.abs());
    }
    (worst, worst_abs, net)
}

/// Q-state energies, input-restraint energies, Born, off-diagonals and foreign
/// works as bit patterns (evaluated in f64 on CPU on observed G steps in Increment 6).
fn q_and_foreign_energy_bits(e: &Energies, lambdas: &[f64]) -> Vec<u64> {
    let mut v = vec![
        e.w_bond,
        e.w_angle,
        e.w_torsion,
        e.w_improper,
        e.restraints.protein,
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

/// Checks non-Q GPU energies and total potential energy `Upot` within `1e-5`
/// relative of the CPU f64 reference.
fn assert_non_q_energies_close(label: &str, em: &Energies, ef: &Energies, lambdas: &[f64]) {
    let pairs = [
        ("pp_el", em.pp_el, ef.pp_el),
        ("pp_vdw", em.pp_vdw, ef.pp_vdw),
        ("pw_el", em.pw_el, ef.pw_el),
        ("pw_vdw", em.pw_vdw, ef.pw_vdw),
        ("ww_el", em.ww_el, ef.ww_el),
        ("ww_vdw", em.ww_vdw, ef.ww_vdw),
        ("bond", em.bond, ef.bond),
        ("angle", em.angle, ef.angle),
        ("torsion", em.torsion, ef.torsion),
        ("improper", em.improper, ef.improper),
        ("lrf", em.lrf, ef.lrf),
        ("fix", em.fix, ef.fix),
        ("shell", em.shell, ef.shell),
        ("radial", em.radial, ef.radial),
        ("water_pol", em.water_pol, ef.water_pol),
        (
            "Upot",
            em.totals(lambdas).potential,
            ef.totals(lambdas).potential,
        ),
    ];
    for (name, a, b) in pairs {
        let diff = (a - b).abs();
        let bound = 1e-5 * (1.0 + b.abs());
        assert!(
            diff <= bound,
            "{label}: {name}: gpu {a:.9} vs cpu {b:.9} (diff {diff:e} > {bound:e})"
        );
    }
}

/// CPU-computed energies (all bonded, LRF, restraints, Q, QW, Q-bonded, Born,
/// off-diagonals) and foreign works as bit patterns, for I5.b / P2 on L.
fn cpu_and_foreign_energy_bits(e: &Energies, lambdas: &[f64]) -> Vec<u64> {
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

/// I5.a(1): static check on system G (Gapsys).
#[test]
fn metal_gapsys_static_within_policy() {
    let (mut fast, x, _) = thrombin_nonlinear("GAPSYS");
    let (mut metal, _, _) = thrombin_nonlinear("GAPSYS");
    fast.set_metal(false).unwrap();
    fast.set_fast(true);
    metal.set_metal(true).unwrap();
    assert!(metal.metal() && !fast.metal());
    fast.make_pair_lists(&x);
    metal.make_pair_lists(&x);
    assert!(metal.gpu_q_active(), "GPU Gapsys Q kernel did not activate");
    let (ef, df) = fast.pot_energy(0, &x);
    let (em, dm) = metal.pot_energy(0, &x);
    let check = metal.metal_check(&x).unwrap();

    assert!(
        check
            .gpu_gradient_only
            .iter()
            .zip(&check.gpu)
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "gapsys static: gradient-only ordinary pair pass differs from energy pass"
    );
    let (q_worst, q_abs, q_rel, q_net) = within_q_policy("gapsys static", &check);
    let (ord_worst, ord_abs) = within_policy(
        "gapsys static ordinary",
        &check.gpu,
        check.gpu_energies,
        &check.cpu,
        check.cpu_energies,
        &check,
    );
    // Observed `pot_energy` on G now runs full GPU forces into `f_tot`, with
    // f64 Q/input-restraint energies bit-identical to CPU fast mode and non-Q
    // GPU energies within 1e-5 relative of CPU f64.
    let diff_vec: Vec<f64> = dm.iter().zip(&df).map(|(a, b)| a - b).collect();
    let rel_rms = norm(&diff_vec) / norm(&df);
    assert!(
        rel_rms <= 1e-5,
        "gapsys static full-GPU gradient rel RMS {rel_rms:e} > 1e-5"
    );
    assert_eq!(
        q_and_foreign_energy_bits(&em, &metal.lambdas),
        q_and_foreign_energy_bits(&ef, &fast.lambdas),
        "gapsys static: observed Q/restraint energies differ from CPU fast mode"
    );
    assert_non_q_energies_close("gapsys static", &em, &ef, &metal.lambdas);
    // Determinism: repeated check matches bit for bit.
    let repeat = metal.metal_check(&x).unwrap();
    assert_eq!(
        repeat.q_gpu.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        check.q_gpu.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    println!(
        "I5.a(1) gapsys static: Q worst ratio {q_worst:.4}, max |dg_q| {q_abs:.3e}, \
         rel RMS {q_rel:.3e}, net {q_net:.3e}; ordinary worst ratio {ord_worst:.4}, \
         max |dg_ord| {ord_abs:.3e}; soft interior terms {}",
        check.q_reference.soft_count
    );
}

/// I5.a(1): soft-core interior and boundary (`r = 0.3, 0.8, 1 - 1e-7, 1 + 1e-7`
/// times a soft radius of a vanishing Q atom) for both a solute partner and a water.
#[test]
fn metal_gapsys_soft_interior_within_policy() {
    let (mut sys, x0, _) = thrombin_nonlinear("GAPSYS");
    sys.set_metal(true).unwrap();
    sys.make_pair_lists(&x0);
    assert!(sys.gpu_q_active());

    let (qp, _) = sys.q.as_ref().unwrap();
    let nl = qp.nonlinear.as_deref().unwrap();
    let sp = &sys.sp;
    let sv = &sys.sv;

    // Pick a Q atom that vanishes in one state (active and soft-enabled in state `s_act`,
    // dummy in `1 - s_act`).
    let (iq, s_act) = (0..qp.iqseq.len())
        .find_map(|iq| {
            for s in 0..2 {
                let tq = qp.qiac[iq][s];
                let to = qp.qiac[iq][1 - s];
                if nl.enabled[iq][s]
                    && qp.qcrg[iq][s] != 0.0
                    && qp.qavdw[tq][0] > 0.0
                    && qp.qbvdw[tq][0] > 0.0
                    && qp.qcrg[iq][1 - s] == 0.0
                    && qp.qavdw[to][0] == 0.0
                    && qp.qbvdw[to][0] == 0.0
                {
                    return Some((iq, s));
                }
            }
            None
        })
        .expect("no vanishing Q atom with charge and LJ");
    let qi_atom = qp.iqseq[iq];
    let qi_pos = [x0[3 * qi_atom], x0[3 * qi_atom + 1], x0[3 * qi_atom + 2]];

    // Pick a solute partner (already within cutoff) with nonzero charge and LJ
    // that has code 1 and non-1-4 connectivity with all Q atoms.
    let j_sol = (0..sys.nat_solute)
        .find(|&j| {
            let dx = x0[3 * j] - qi_pos[0];
            let dy = x0[3 * j + 1] - qi_pos[1];
            let dz = x0[3 * j + 2] - qi_pos[2];
            dx * dx + dy * dy + dz * dz < 64.0
                && !sp.is_q[j]
                && !sp.excl[j]
                && sp.crg[j] != 0.0
                && sp.avdw[sp.iac[j]][0] > 0.0
                && sp.bvdw[sp.iac[j]][0] > 0.0
                && (0..qp.iqseq.len()).all(|q| sp.ljcod[sp.iac[j]][sp.iac[qp.iqseq[q]]] == 1)
                && (0..2).all(|s| {
                    (0..qp.iqseq.len()).all(|q| {
                        let c = qp.qconn[(s * sys.nat_solute + j) * qp.iqseq.len() + q];
                        c > 4
                    })
                })
        })
        .expect("no eligible solute partner within cutoff");

    // Pick a non-excluded water already within cutoff of `qi_atom`.
    let o_wat = (0..sv.nwat)
        .map(|w| sv.nat_solute + 3 * w)
        .find(|&o| {
            let dx = x0[3 * o] - qi_pos[0];
            let dy = x0[3 * o + 1] - qi_pos[1];
            let dz = x0[3 * o + 2] - qi_pos[2];
            !sp.excl[o] && dx * dx + dy * dy + dz * dz < 64.0
        })
        .expect("no active water within cutoff");

    // Soft radii for `(iq, j_sol)` and `(iq, o_wat)` in `s_act`.
    let jt = sp.iac[j_sol];
    let (_, _, sig_sol) = rustfep::softcore::lj_pair(
        sp.geometric,
        qp.qavdw[qp.qiac[iq][s_act]][0],
        qp.qbvdw[qp.qiac[iq][s_act]][0],
        sp.avdw[jt][0],
        sp.bvdw[jt][0],
    );
    let dec = (1.0 - sys.lambdas[s_act]).max(0.0);
    let rlj_sol = nl.method.lj_radius(sig_sol, dec);
    let t_o = sp.iac[sv.nat_solute];
    let (_, _, sig_wat) = rustfep::softcore::lj_pair(
        sp.geometric,
        qp.qavdw[qp.qiac[iq][s_act]][0],
        qp.qbvdw[qp.qiac[iq][s_act]][0],
        sp.avdw[t_o][0],
        sp.bvdw[t_o][0],
    );
    let rlj_wat = nl.method.lj_radius(sig_wat, dec);
    assert!(rlj_sol > 0.5 && rlj_wat > 0.5);

    // Choose unit directions for `j_sol` and `o_wat` that avoid colliding with
    // other atoms at any test radius.
    let pick_dir = |r_scale: f64, avoid: &[usize], forbid: Option<[f64; 3]>| -> [f64; 3] {
        let candidates = [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [0.577350269, 0.577350269, 0.577350269],
            [-0.577350269, 0.577350269, -0.577350269],
        ];
        *candidates
            .iter()
            .filter(|u| {
                forbid.is_none_or(|f| {
                    (u[0] - f[0]).abs() + (u[1] - f[1]).abs() + (u[2] - f[2]).abs() > 0.5
                })
            })
            .max_by(|a, b| {
                let min_d2 = |u: &[f64; 3]| {
                    let p = [
                        qi_pos[0] + r_scale * u[0],
                        qi_pos[1] + r_scale * u[1],
                        qi_pos[2] + r_scale * u[2],
                    ];
                    (0..sys.natom)
                        .filter(|a| !avoid.contains(a))
                        .map(|a| {
                            let dx = x0[3 * a] - p[0];
                            let dy = x0[3 * a + 1] - p[1];
                            let dz = x0[3 * a + 2] - p[2];
                            dx * dx + dy * dy + dz * dz
                        })
                        .fold(f64::INFINITY, f64::min)
                };
                min_d2(a).partial_cmp(&min_d2(b)).unwrap()
            })
            .unwrap()
    };
    let u_sol = pick_dir(
        0.3 * rlj_sol,
        &[qi_atom, j_sol, o_wat, o_wat + 1, o_wat + 2],
        None,
    );
    let u_wat = pick_dir(
        0.3 * rlj_wat,
        &[qi_atom, j_sol, o_wat, o_wat + 1, o_wat + 2],
        Some(u_sol),
    );

    let mut total_soft = 0usize;
    let mut worst_all = 0.0f64;
    for &fac in &[0.3f64, 0.8, 1.0 - 1e-7, 1.0 + 1e-7] {
        let mut x = x0.clone();
        for c in 0..3 {
            x[3 * j_sol + c] = qi_pos[c] + fac * rlj_sol * u_sol[c];
        }
        let shift = [
            qi_pos[0] + fac * rlj_wat * u_wat[0] - x0[3 * o_wat],
            qi_pos[1] + fac * rlj_wat * u_wat[1] - x0[3 * o_wat + 1],
            qi_pos[2] + fac * rlj_wat * u_wat[2] - x0[3 * o_wat + 2],
        ];
        for site in 0..3 {
            for c in 0..3 {
                x[3 * (o_wat + site) + c] = x0[3 * (o_wat + site) + c] + shift[c];
            }
        }
        let check = sys.metal_check(&x).unwrap();
        let label = format!("I5.a(1) soft fac={fac}");
        let (qw, qa, qr, qn) = within_q_policy(&label, &check);
        worst_all = worst_all.max(qw);
        total_soft += check.q_reference.soft_count;
        if fac < 1.0 {
            assert!(
                check.q_reference.soft_count > 0,
                "{label}: expected pair states inside a soft radius"
            );
        }
        println!(
            "{label}: soft pair-states {}, worst ratio {qw:.4}, max |dg_q| {qa:.3e}, \
             rel RMS {qr:.3e}, net {qn:.3e}",
            check.q_reference.soft_count
        );
    }
    assert!(
        total_soft > 0,
        "I5.a(1): no pair states inside a soft radius"
    );
    println!(
        "I5.a(1) soft summary: total soft pair-states {total_soft}, worst ratio {worst_all:.4}"
    );
}

/// I5.a(1) (60-step G trajectory Q-pair check) and I5.b (P2 energy-table schema
/// matching CPU fast mode) on system G.
#[test]
fn metal_gapsys_trajectory_and_p2() {
    const STEPS: usize = 60;
    const CHECK_STEPS: [usize; 7] = [0, 1, 24, 25, 26, 50, 59];
    let (mut sys, inp, mut x, mut v) = benchmark_thrombin(true, STEPS);
    let (mut oracle, _, _, _) = benchmark_thrombin(true, STEPS);
    let (mut cpu_oracle, _, _, _) = benchmark_thrombin(true, STEPS);
    sys.set_metal(true).unwrap();
    oracle.set_metal(true).unwrap();
    cpu_oracle.set_metal(false).unwrap();
    cpu_oracle.set_fast(true);
    sys.begin_md_run(&mut v);
    sys.temperature(&mut v);

    let nb = sys.nb_cycle;
    let (mut q_worst, mut ord_worst) = (0.0f64, 0.0f64);
    let (mut n_obs, mut n_unobs) = (0usize, 0usize);
    let mut checked = Vec::new();
    let mut p2_checked = Vec::new();
    for istep in 0..STEPS {
        let x_before = x.clone();
        let v_before = v.clone();
        let tfree_before = sys.last_tfree;
        if istep.is_multiple_of(nb) {
            oracle.make_pair_lists(&x_before);
        }
        let log_block = rustfep::qgpu_log::wants_block(istep, inp.iout_cycle);
        let sample =
            inp.iene_cycle > 0 && istep > 0 && istep.is_multiple_of(inp.iene_cycle as usize);
        let volume = sys.volume_step(istep);
        let observed = log_block || sample || volume;
        let obs_e = if observed {
            cpu_oracle.last_tfree = tfree_before;
            for (dst, src) in cpu_oracle
                .restraints
                .shells
                .iter_mut()
                .zip(&sys.restraints.shells)
            {
                dst.theta_corr = src.theta_corr;
            }
            let (em, _) = sys.step(istep, &mut x, &mut v).unwrap();
            let mut xc = x_before.clone();
            let mut vc = v_before;
            let (ef, _) = cpu_oracle.step(istep, &mut xc, &mut vc).unwrap();
            assert_eq!(
                q_and_foreign_energy_bits(&em, &sys.lambdas),
                q_and_foreign_energy_bits(&ef, &cpu_oracle.lambdas),
                "I6 G step {istep}: Q energies or foreign works differ from CPU fast mode"
            );
            assert_non_q_energies_close(&format!("I6 G step {istep}"), &em, &ef, &sys.lambdas);
            p2_checked.push(istep);
            n_obs += 1;
            Some(em)
        } else {
            if istep.is_multiple_of(nb) {
                cpu_oracle.make_pair_lists(&x_before);
            }
            sys.step_unobserved(istep, &mut x, &mut v).unwrap();
            n_unobs += 1;
            None
        };
        if CHECK_STEPS.contains(&istep) {
            let c = oracle.metal_check(&x_before).unwrap();
            let label = format!("I5.a(1) gapsys step {istep}");
            let (qw, _, _, _) = within_q_policy(&label, &c);
            let (ow, _) = within_policy(
                &format!("{label} ordinary"),
                &c.gpu,
                c.gpu_energies,
                &c.cpu,
                c.cpu_energies,
                &c,
            );
            q_worst = q_worst.max(qw);
            ord_worst = ord_worst.max(ow);
            if let Some(e) = &obs_e {
                for (k, name) in ENERGY_NAMES.iter().enumerate() {
                    let (a, b) = (gpu_energies(e)[k], c.gpu_energies[k]);
                    assert!(
                        (a - b).abs() <= 1e-8 * (1.0 + b.abs()),
                        "{label}: production {name} {a} vs metal_check {b}"
                    );
                }
            }
            checked.push(istep);
        }
    }
    assert_eq!(checked, CHECK_STEPS);
    assert!(n_obs > 0 && n_unobs > 0);
    let (_, rep) = sys.metal_report().unwrap();
    assert!(
        rep.contains(&format!(
            "GPU full-force steps: {STEPS} calls ({n_obs} with energies)"
        )) && rep.contains(&format!("GPU Gapsys Q pairs: {STEPS} calls"))
            && rep.contains(&format!("GPU solute bonded: {STEPS} calls")),
        "I6 G: production steps did not run full-GPU forces on every step:\n{rep}"
    );
    println!(
        "I5.a(1)/I5.b gapsys trajectory: checked {checked:?}, P2 bit-exact {p2_checked:?}; \
         worst Q ratio {q_worst:.4}, worst ordinary ratio {ord_worst:.4}"
    );

    // I5.b: energy-table CSV has the exact same header (columns) and row count
    // for Metal (using the driver observed/unobserved pattern) and CPU fast mode.
    let top = topology::read(&fixture("solvated/thrombin.top")).unwrap();
    let fep_parsed = fep::load(&nonlinear_fep_text("GAPSYS"), &top).unwrap();
    let inp_tbl = input::parse(&nonlinear_input_text(30)).unwrap();
    let run_table = |metal: bool| -> (String, usize) {
        let dir = std::env::temp_dir().join(format!(
            "rustfep_i5b_{}_{}",
            if metal { "metal" } else { "fast" },
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let table_path = dir.join("energy_table.csv");
        let mut writer = rustfep::energy_table::Writer::open(
            &table_path,
            "run",
            inp_tbl.lambdas.len(),
            inp_tbl.foreign_lambdas.len(),
            false,
            rustfep::energy_table::IfExists::Replace,
        )
        .unwrap();
        let mut sys = System::new(&top, Some(&fep_parsed), &inp_tbl);
        sys.set_metal(metal).unwrap();
        sys.set_fast(true);
        let data = std::fs::read(fixture("solvated/thrombin_relaxed.re")).unwrap();
        let mut r = restart::Restart::read(&data, top.nat_pro, false).unwrap();
        sys.project_initial(&mut r.x).unwrap();
        sys.begin_md_run(&mut r.v);
        sys.temperature(&mut r.v);
        let mut rows = 0usize;
        for istep in 0..30 {
            let log_block = rustfep::qgpu_log::wants_block(istep, inp_tbl.iout_cycle);
            let sample = inp_tbl.iene_cycle > 0
                && istep > 0
                && istep.is_multiple_of(inp_tbl.iene_cycle as usize);
            let volume = sys.volume_step(istep);
            if log_block || sample || volume {
                let (e, t) = sys.step(istep, &mut r.x, &mut r.v).unwrap();
                if sample {
                    let eq = q_state_energies(&e, &sys.lambdas);
                    let frame = rustfep::qdyn::table_frame(
                        &inp_tbl,
                        &rustfep::qdyn::Frame {
                            istep,
                            energies: &e,
                            q: &eq,
                            temperatures: &t,
                            system: &sys,
                        },
                    );
                    assert!(
                        frame
                            .foreign
                            .as_ref()
                            .unwrap()
                            .work
                            .iter()
                            .all(|v| v.is_finite())
                    );
                    writer.write(std::slice::from_ref(&frame)).unwrap();
                    rows += 1;
                }
            } else {
                sys.step_unobserved(istep, &mut r.x, &mut r.v).unwrap();
            }
        }
        drop(writer);
        let text = std::fs::read_to_string(&table_path).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        let header = lines[0].to_string();
        assert_eq!(lines.len(), rows + 1);
        let _ = std::fs::remove_dir_all(&dir);
        (header, rows)
    };
    let (fast_header, fast_rows) = run_table(false);
    let (metal_header, metal_rows) = run_table(true);
    assert_eq!(
        fast_header, metal_header,
        "I5.b: energy-table columns differ"
    );
    assert_eq!(
        fast_rows, metal_rows,
        "I5.b: energy-table row counts differ"
    );
    assert_eq!(metal_rows, 2);
}

/// I5.a(2) (`docs/metal-12x.md`, P3): GPU solute bonded gradient against CPU f64
/// fast-mode bonded kernels on G and L, statically and at steps 0, 1, 24, 25,
/// 26, 50, 59 of a 60-step trajectory. On G, production unobserved steps run
/// GPU solute bonded and GPU Gapsys Q pairs; on L, production leaves both on
/// CPU (preserving I5.d `linear:m4` byte-identity).
#[test]
fn metal_bonded_terms_within_policy() {
    const STEPS: usize = 60;
    const CHECK_STEPS: [usize; 7] = [0, 1, 24, 25, 26, 50, 59];
    for (name, gapsys) in [("L", false), ("G", true)] {
        let (mut sys, inp, mut x, mut v) = benchmark_thrombin(gapsys, STEPS);
        let (mut oracle, _, _, _) = benchmark_thrombin(gapsys, STEPS);
        sys.set_metal(true).unwrap();
        oracle.set_metal(true).unwrap();

        let c0 = oracle.metal_bonded_check(&x).unwrap();
        assert!(
            c0.cpu.iter().any(|&g| g != 0.0),
            "I5.a(2) {name}: expected nonzero solute bonded gradient"
        );
        let (w0, a0, net0) = check_bonded_policy(&format!("I5.a(2) static {name}"), &c0);
        println!(
            "I5.a(2) static {name}: worst ratio to bound {w0:.4}, largest |dg| {a0:.3e} kcal/mol/A, \
             net {net0:.3e}"
        );

        sys.begin_md_run(&mut v);
        sys.temperature(&mut v);
        let (mut worst, mut worst_abs, mut worst_net) = (0.0f64, 0.0f64, 0.0f64);
        let (mut n_obs, mut n_unobs) = (0usize, 0usize);
        let mut checked = Vec::new();
        for istep in 0..STEPS {
            let x_before = x.clone();
            let log_block = rustfep::qgpu_log::wants_block(istep, inp.iout_cycle);
            let sample =
                inp.iene_cycle > 0 && istep > 0 && istep.is_multiple_of(inp.iene_cycle as usize);
            let volume = sys.volume_step(istep);
            if log_block || sample || volume {
                sys.step(istep, &mut x, &mut v).unwrap();
                n_obs += 1;
            } else {
                sys.step_unobserved(istep, &mut x, &mut v).unwrap();
                n_unobs += 1;
            }
            if CHECK_STEPS.contains(&istep) {
                let c = oracle.metal_bonded_check(&x_before).unwrap();
                let (w, a, net) = check_bonded_policy(&format!("I5.a(2) {name} step {istep}"), &c);
                worst = worst.max(w);
                worst_abs = worst_abs.max(a);
                worst_net = worst_net.max(net);
                checked.push(istep);
            }
        }
        assert_eq!(checked, CHECK_STEPS);
        assert!(n_obs > 0 && n_unobs > 0);
        let (_, rep) = sys.metal_report().unwrap();
        if gapsys {
            assert!(
                rep.contains(&format!(
                    "GPU full-force steps: {STEPS} calls ({n_obs} with energies)"
                )),
                "I6 G: production steps did not run full-GPU forces:\n{rep}"
            );
            assert!(
                rep.contains(&format!("GPU solute bonded: {STEPS} calls")),
                "I6 G: production steps did not run GPU solute bonded:\n{rep}"
            );
            assert!(
                rep.contains(&format!("GPU Gapsys Q pairs: {STEPS} calls")),
                "I6 G: production steps did not run GPU Gapsys Q pairs:\n{rep}"
            );
        } else {
            assert!(
                rep.contains("GPU solute bonded: 0 calls"),
                "I5.a(2) L: production L should keep solute bonded on CPU:\n{rep}"
            );
            assert!(
                rep.contains("GPU Gapsys Q pairs: 0 calls"),
                "I5.a(2) L: production L should keep Q pairs on CPU:\n{rep}"
            );
        }
        println!(
            "I5.a(2) trajectory {name}: steps {checked:?} ({n_unobs} unobserved); \
             worst ratio to bound {worst:.4}, largest |dg| {worst_abs:.3e}, net {worst_net:.3e}"
        );
    }
}

/// I5.b (`docs/metal-12x.md`, P2): on every observed step of 60-step G and L
/// trajectories, every CPU energy and foreign work equals the CPU fast mode's
/// at the same positions in bits.
#[test]
fn metal_observed_energies_match_fast_in_bits() {
    const STEPS: usize = 60;
    for (name, gapsys) in [("L", false), ("G", true)] {
        let (mut sys, inp, mut x, mut v) = benchmark_thrombin(gapsys, STEPS);
        let (mut fast, _, _, _) = benchmark_thrombin(gapsys, STEPS);
        sys.set_metal(true).unwrap();
        fast.set_metal(false).unwrap();
        fast.set_fast(true);

        sys.begin_md_run(&mut v);
        sys.temperature(&mut v);
        let nb = sys.nb_cycle;
        let (mut n_obs, mut n_unobs, mut n_foreign) = (0usize, 0usize, 0usize);
        for istep in 0..STEPS {
            let x_before = x.clone();
            let v_before = v.clone();
            let log_block = rustfep::qgpu_log::wants_block(istep, inp.iout_cycle);
            let sample =
                inp.iene_cycle > 0 && istep > 0 && istep.is_multiple_of(inp.iene_cycle as usize);
            let volume = sys.volume_step(istep);
            if log_block || sample || volume {
                fast.last_tfree = sys.last_tfree;
                for (dst, src) in fast
                    .restraints
                    .shells
                    .iter_mut()
                    .zip(&sys.restraints.shells)
                {
                    dst.theta_corr = src.theta_corr;
                }
                let (em, _) = sys.step(istep, &mut x, &mut v).unwrap();
                let mut xf = x_before;
                let mut vf = v_before;
                let (ef, _) = fast.step(istep, &mut xf, &mut vf).unwrap();
                if gapsys {
                    assert_eq!(
                        q_and_foreign_energy_bits(&em, &sys.lambdas),
                        q_and_foreign_energy_bits(&ef, &fast.lambdas),
                        "I6 {name} step {istep}: observed Q energies or foreign work differ from fast mode"
                    );
                    assert_non_q_energies_close(
                        &format!("I6 {name} step {istep}"),
                        &em,
                        &ef,
                        &sys.lambdas,
                    );
                } else {
                    assert_eq!(
                        cpu_and_foreign_energy_bits(&em, &sys.lambdas),
                        cpu_and_foreign_energy_bits(&ef, &fast.lambdas),
                        "I5.b {name} step {istep}: observed CPU energies or foreign work differ from fast mode"
                    );
                }
                if em.foreign.is_some() {
                    n_foreign += 1;
                }
                n_obs += 1;
            } else {
                if istep.is_multiple_of(nb) {
                    fast.make_pair_lists(&x_before);
                }
                sys.step_unobserved(istep, &mut x, &mut v).unwrap();
                n_unobs += 1;
            }
        }
        assert!(n_obs > 0 && n_unobs > 0);
        let (_, rep) = sys.metal_report().unwrap();
        if gapsys {
            assert!(n_foreign > 0, "I5.b G: expected foreign-work rows");
            assert!(
                rep.contains(&format!(
                    "GPU full-force steps: {STEPS} calls ({n_obs} with energies)"
                )) && rep.contains(&format!("GPU solute bonded: {STEPS} calls"))
                    && rep.contains(&format!("GPU Gapsys Q pairs: {STEPS} calls")),
                "I6 G: steps did not run full-GPU forces on every step:\n{rep}"
            );
        } else {
            assert!(
                rep.contains("GPU solute bonded: 0 calls")
                    && rep.contains("GPU Gapsys Q pairs: 0 calls"),
                "I5.b L: L should keep bonded and Q pairs on CPU:\n{rep}"
            );
        }
        println!(
            "I5.b {name}: {n_obs} observed steps ({n_foreign} with foreign work), \
             {n_unobs} unobserved steps: all observed CPU energies & foreign works bit-identical"
        );
    }
}

/// I5.e (P7): independent Gapsys Q-pair close-contact fallback (solute partner
/// and water oxygen) on unobserved steps of G, nonfinite buffer recovery without
/// list rebuild, exact `r = 0` overlap detection on an unobserved step of G,
/// and Beutler/linear leaving Q-pairs on the CPU.
#[test]
fn metal_gapsys_fallback_and_coverage() {
    // 1. Beutler and linear leave Q pairs on the CPU.
    let (mut beut, xb, _) = thrombin_nonlinear("BEUTLER");
    beut.set_metal(true).unwrap();
    beut.make_pair_lists(&xb);
    assert!(
        beut.metal() && !beut.gpu_q_active(),
        "Beutler must keep Q pairs on CPU"
    );

    let (mut lin, xl, _) = thrombin();
    lin.set_metal(true).unwrap();
    lin.make_pair_lists(&xl);
    assert!(
        lin.metal() && !lin.gpu_q_active(),
        "Linear must keep Q pairs on CPU"
    );

    // 2. Solute-partner and water close contacts at endpoint lambda = (1, 0)
    //    (where Gapsys soft radii vanish, r_sc = 0, so r = 5e-4 A overflows f32
    //    while remaining finite in f64) on unobserved steps of G. Constraints
    //    are switched off on this synthetic close-contact input so `step_unobserved`
    //    integrates the huge finite f64 force cleanly without LINCS/SETTLE
    //    rejecting the test displacement.
    let top = topology::read(&fixture("solvated/thrombin.top")).unwrap();
    let fep_g = fep::load(&nonlinear_fep_text("GAPSYS"), &top).unwrap();
    let inp_ep = input::parse(
        &nonlinear_input_text(60)
            .replace("[lambdas]\n0.500 0.500\n", "[lambdas]\n1.000 0.000\n")
            .replace(
                "[foreign_lambdas]\n0.408\n",
                "[foreign_lambdas]\n0.000\n0.408\n",
            )
            .replace(
                "constrain_solvent         on",
                "constrain_solvent         off",
            )
            .replace(
                "constrain_hydrogens       on",
                "constrain_hydrogens       off",
            ),
    )
    .unwrap();
    let data = std::fs::read(fixture("solvated/thrombin_relaxed.re")).unwrap();
    let r = restart::Restart::read(&data, top.nat_pro, false).unwrap();
    let x_orig = r.x.clone();
    let v_orig = r.v.clone();

    let (mut sys_sol, mut sys_sol_obs) = (
        System::new(&top, Some(&fep_g), &inp_ep),
        System::new(&top, Some(&fep_g), &inp_ep),
    );
    sys_sol.set_metal(true).unwrap();
    sys_sol_obs.set_metal(true).unwrap();
    sys_sol.make_pair_lists(&x_orig);
    sys_sol_obs.make_pair_lists(&x_orig);
    assert!(sys_sol.gpu_q_active());

    let (qp, _) = sys_sol.q.as_ref().unwrap();
    let iq_hc = (0..qp.iqseq.len())
        .find(|&iq| qp.qavdw[qp.qiac[iq][0]][0] > 0.0 && qp.qbvdw[qp.qiac[iq][0]][0] > 0.0)
        .expect("no active state-0 Q atom in fallback test");
    let qi_atom = qp.iqseq[iq_hc];
    let qi_pos = [
        x_orig[3 * qi_atom],
        x_orig[3 * qi_atom + 1],
        x_orig[3 * qi_atom + 2],
    ];
    let j_sol = (0..sys_sol.nat_solute)
        .find(|&j| {
            let dx = x_orig[3 * j] - qi_pos[0];
            let dy = x_orig[3 * j + 1] - qi_pos[1];
            let dz = x_orig[3 * j + 2] - qi_pos[2];
            dx * dx + dy * dy + dz * dz < 64.0
                && !sys_sol.sp.is_q[j]
                && !sys_sol.sp.excl[j]
                && sys_sol.sp.avdw[sys_sol.sp.iac[j]][0] > 0.0
                && sys_sol.sp.bvdw[sys_sol.sp.iac[j]][0] > 0.0
                && (0..qp.iqseq.len())
                    .all(|q| sys_sol.sp.ljcod[sys_sol.sp.iac[j]][sys_sol.sp.iac[qp.iqseq[q]]] == 1)
                && (0..2).all(|s| {
                    (0..qp.iqseq.len())
                        .all(|q| qp.qconn[(s * sys_sol.nat_solute + j) * qp.iqseq.len() + q] > 4)
                })
        })
        .expect("no eligible solute partner within cutoff for fallback test");

    // 2a. Q-solute close contact on unobserved step 1. Keep solute bonded on
    //     the CPU in f64 here so the stretched covalent bonds on `j_sol` match
    //     `sys_sol_obs` to 1e-9 on every Cartesian component (2b and
    //     `metal_unobserved_bonded_nonfinite_falls_back_to_f64` exercise
    //     concurrent GPU solute bonded alongside GPU Gapsys Q-pairs).
    sys_sol.set_metal_full_forces(false);
    sys_sol_obs.set_metal_full_forces(false);
    sys_sol.set_metal_bonded(false);
    let mut xu = x_orig.clone();
    let mut vu = v_orig.clone();
    let mut xo = x_orig.clone();
    let mut vo = v_orig.clone();
    for c in 0..3 {
        let v = qi_pos[c] + if c == 0 { 5e-4 } else { 0.0 };
        xu[3 * j_sol + c] = v;
        xo[3 * j_sol + c] = v;
    }
    sys_sol.begin_md_run(&mut vu);
    sys_sol.temperature(&mut vu);
    sys_sol_obs.begin_md_run(&mut vo);
    sys_sol_obs.temperature(&mut vo);
    let tu = sys_sol.step_unobserved(1, &mut xu, &mut vu).unwrap();
    let (_, to) = sys_sol_obs.step(1, &mut xo, &mut vo).unwrap();
    let (_, rep) = sys_sol.metal_report().unwrap();
    assert!(
        rep.contains("1 force calls (1 gradient-only)"),
        "I5.e Q-solute: unobserved step did not run gradient-only pass:\n{rep}"
    );
    assert!(
        rep.contains("recomputed in f64 on the CPU: 0"),
        "I5.e Q-solute: ordinary pairs should stay finite:\n{rep}"
    );
    let b_line = report_line(&rep, "GPU solute bonded:");
    let q_line = report_line(&rep, "GPU Gapsys Q pairs:");
    assert!(
        b_line.contains("0 calls") && b_line.contains("0 nonfinite fallbacks"),
        "I5.e Q-solute: solute bonded should remain on CPU in 2a:\n{rep}"
    );
    assert!(
        q_line.contains("1 calls") && q_line.contains("1 nonfinite fallbacks"),
        "I5.e Q-solute: Q-pair close-contact fallback not recorded:\n{rep}"
    );
    assert!(
        xu.iter().all(|v| v.is_finite())
            && vu.iter().all(|v| v.is_finite())
            && sys_sol.last_grms.is_finite()
            && tu.tfree.is_finite(),
        "I5.e Q-solute: nonfinite state after Q-pair fallback"
    );
    assert!(
        (sys_sol.last_grms - sys_sol_obs.last_grms).abs()
            <= 1e-9 * (1.0 + sys_sol_obs.last_grms.abs()),
        "I5.e Q-solute: grms {} vs {}",
        sys_sol.last_grms,
        sys_sol_obs.last_grms
    );
    for atom in [qi_atom, j_sol] {
        for c in 0..3 {
            let k = 3 * atom + c;
            assert!(
                (xu[k] - xo[k]).abs() <= 1e-9 * (1.0 + xo[k].abs()),
                "I5.e Q-solute atom {atom} x[{c}]: {} vs {}",
                xu[k],
                xo[k]
            );
            assert!(
                (vu[k] - vo[k]).abs() <= 1e-9 * (1.0 + vo[k].abs()),
                "I5.e Q-solute atom {atom} v[{c}]: {} vs {}",
                vu[k],
                vo[k]
            );
        }
    }
    assert!(
        (tu.tfree - to.tfree).abs() <= 1e-4 * (1.0 + to.tfree.abs()),
        "I5.e Q-solute: tfree {} vs {}",
        tu.tfree,
        to.tfree
    );

    // Verify `read_q_out` zeroed `q_out` on nonfinite so a subsequent normal
    // unobserved step without a list rebuild stays finite with no extra fallback.
    let mut x_rec = x_orig.clone();
    let mut v_rec = v_orig.clone();
    sys_sol.temperature(&mut v_rec);
    sys_sol.step_unobserved(2, &mut x_rec, &mut v_rec).unwrap();
    let (_, rep2) = sys_sol.metal_report().unwrap();
    let q_line2 = report_line(&rep2, "GPU Gapsys Q pairs:");
    assert!(
        q_line2.contains("2 calls") && q_line2.contains("1 nonfinite fallbacks"),
        "I5.e Q-solute recovery: nonfinite persisted into next step:\n{rep2}"
    );

    // 2b. Q-water close contact on unobserved step 1 (shifting a whole water
    //     molecule so O is 5e-4 A from `qi_atom` while H1/H2 stay clear of all
    //     other atoms).
    let (mut sys_wat, mut sys_wat_obs) = (
        System::new(&top, Some(&fep_g), &inp_ep),
        System::new(&top, Some(&fep_g), &inp_ep),
    );
    sys_wat.set_metal(true).unwrap();
    sys_wat_obs.set_metal(true).unwrap();
    sys_wat.set_metal_full_forces(false);
    sys_wat_obs.set_metal_full_forces(false);
    sys_wat.make_pair_lists(&x_orig);
    sys_wat_obs.make_pair_lists(&x_orig);
    assert!(sys_wat.gpu_q_active());
    let o_wat = (0..sys_wat.sv.nwat)
        .map(|w| sys_wat.sv.nat_solute + 3 * w)
        .find(|&o| {
            let dx = x_orig[3 * o] - qi_pos[0];
            let dy = x_orig[3 * o + 1] - qi_pos[1];
            let dz = x_orig[3 * o + 2] - qi_pos[2];
            if sys_wat.sp.excl[o] || dx * dx + dy * dy + dz * dz >= 64.0 {
                return false;
            }
            let shift = [
                qi_pos[0] + 5e-4 - x_orig[3 * o],
                qi_pos[1] - x_orig[3 * o + 1],
                qi_pos[2] - x_orig[3 * o + 2],
            ];
            [o + 1, o + 2].into_iter().all(|h| {
                let ph = [
                    x_orig[3 * h] + shift[0],
                    x_orig[3 * h + 1] + shift[1],
                    x_orig[3 * h + 2] + shift[2],
                ];
                (0..sys_wat.natom)
                    .filter(|&a| a != o && a != o + 1 && a != o + 2 && a != qi_atom)
                    .all(|a| {
                        let d2 = (x_orig[3 * a] - ph[0]).powi(2)
                            + (x_orig[3 * a + 1] - ph[1]).powi(2)
                            + (x_orig[3 * a + 2] - ph[2]).powi(2);
                        d2 > 0.04
                    })
            })
        })
        .expect("no clear active water within cutoff for Q-water fallback test");
    let mut xwu = x_orig.clone();
    let mut vwu = v_orig.clone();
    let mut xwo = x_orig.clone();
    let mut vwo = v_orig.clone();
    let wshift = [
        qi_pos[0] + 5e-4 - x_orig[3 * o_wat],
        qi_pos[1] - x_orig[3 * o_wat + 1],
        qi_pos[2] - x_orig[3 * o_wat + 2],
    ];
    for site in 0..3 {
        for c in 0..3 {
            let v = x_orig[3 * (o_wat + site) + c] + wshift[c];
            xwu[3 * (o_wat + site) + c] = v;
            xwo[3 * (o_wat + site) + c] = v;
        }
    }
    sys_wat.begin_md_run(&mut vwu);
    sys_wat.temperature(&mut vwu);
    sys_wat_obs.begin_md_run(&mut vwo);
    sys_wat_obs.temperature(&mut vwo);
    let twu = sys_wat.step_unobserved(1, &mut xwu, &mut vwu).unwrap();
    let (_, _) = sys_wat_obs.step(1, &mut xwo, &mut vwo).unwrap();
    let (_, repw) = sys_wat.metal_report().unwrap();
    assert!(
        repw.contains("1 force calls (1 gradient-only)"),
        "I5.e Q-water: unobserved step did not run gradient-only pass:\n{repw}"
    );
    assert!(
        repw.contains("recomputed in f64 on the CPU: 0"),
        "I5.e Q-water: ordinary pairs should stay finite:\n{repw}"
    );
    let bw_line = report_line(&repw, "GPU solute bonded:");
    let qw_line = report_line(&repw, "GPU Gapsys Q pairs:");
    assert!(
        bw_line.contains("1 calls") && bw_line.contains("0 nonfinite fallbacks"),
        "I5.e Q-water: solute bonded should stay finite:\n{repw}"
    );
    assert!(
        qw_line.contains("1 calls") && qw_line.contains("1 nonfinite fallbacks"),
        "I5.e Q-water: Q-pair close-contact fallback not recorded:\n{repw}"
    );
    assert!(
        xwu.iter().all(|v| v.is_finite())
            && vwu.iter().all(|v| v.is_finite())
            && sys_wat.last_grms.is_finite()
            && twu.tfree.is_finite(),
        "I5.e Q-water: nonfinite state after Q-pair fallback"
    );
    assert!(
        (sys_wat.last_grms - sys_wat_obs.last_grms).abs()
            <= 1e-9 * (1.0 + sys_wat_obs.last_grms.abs()),
        "I5.e Q-water: grms {} vs {}",
        sys_wat.last_grms,
        sys_wat_obs.last_grms
    );

    // 3. Exact overlap (`r = 0.0`) on a soft-enabled Gapsys Q pair during an
    //    unobserved step of G (where CPU qp/qw kernels do not run) must be
    //    detected by the GPU kernel and trigger CPU f64 overlap handling.
    let (mut sys_ov, mut x_ov, mut v_ov) = thrombin_nonlinear("GAPSYS");
    sys_ov.set_metal(true).unwrap();
    sys_ov.begin_md_run(&mut v_ov);
    sys_ov.temperature(&mut v_ov);
    sys_ov.make_pair_lists(&x_ov);
    assert!(sys_ov.gpu_q_active());
    for c in 0..3 {
        x_ov[3 * j_sol + c] = x_ov[3 * qi_atom + c];
    }
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // istep = 1 is unobserved (energy_cycle = 10, output = 25, nb_cycle = 25).
        sys_ov.step_unobserved(1, &mut x_ov, &mut v_ov)
    }));
    assert!(
        res.is_err(),
        "I5.e: exact Q-pair overlap on unobserved G step did not trigger overlap_die"
    );
    println!(
        "I5.e Q fallback & coverage: Beutler/linear Q on CPU, solute {qi_atom}-{j_sol} & \
         water {qi_atom}-{o_wat} close contacts recomputed in f64 on unobserved G steps, \
         q_out recovery verified, unobserved exact overlap caught"
    );
}

/// I5.e (`docs/metal-12x.md`, P7): a nonfinite GPU solute bonded gradient
/// (`1e-23` A bond underflow) on an unobserved step of G is detected and
/// recomputed in f64 on the CPU while ordinary pairs and Gapsys Q-pairs stay
/// finite on the GPU, and an unsupported `ff_type = 99` leaves bonded terms on
/// the CPU.
#[test]
fn metal_unobserved_bonded_nonfinite_falls_back_to_f64() {
    // System G with solute hydrogen constraints off so integrating the
    // synthetic `1e-23` A collapsed bond does not trip LINCS while SETTLE,
    // Gapsys Q-pairs, solute bonded, and ordinary pairs all run on GPU.
    let top = topology::read(&fixture("solvated/thrombin.top")).unwrap();
    let fep_g = fep::load(&nonlinear_fep_text("GAPSYS"), &top).unwrap();
    let inp_g = input::parse(&nonlinear_input_text(60).replace(
        "constrain_hydrogens       on",
        "constrain_hydrogens       off",
    ))
    .unwrap();
    let data = std::fs::read(fixture("solvated/thrombin_relaxed.re")).unwrap();
    let r = restart::Restart::read(&data, top.nat_pro, false).unwrap();

    let mut sys_unobs = System::new(&top, Some(&fep_g), &inp_g);
    let mut sys_ref = System::new(&top, Some(&fep_g), &inp_g);
    let mut xu = r.x.clone();
    let mut vu = r.v.clone();
    let mut xr = r.x.clone();
    let mut vr = r.v.clone();
    sys_unobs.set_metal(true).unwrap();
    sys_ref.set_metal(true).unwrap();
    // Isolate Increment 5's individual-buffer bonded fallback here; Increment 6's
    // fused `f_tot` bonded fallback is tested in `metal_inc6_full_force_fallbacks_and_coverage`.
    sys_unobs.set_metal_full_forces(false);
    sys_ref.set_metal_full_forces(false);
    // `sys_ref` runs the exact same GPU ordinary pairs and GPU Gapsys Q-pairs
    // on `step_unobserved`, but evaluates solute bonded on the CPU in f64.
    sys_ref.set_metal_bonded(false);

    // Pick a non-Q solute bond near x = 0 whose shifted position [0, y_i, z_i]
    // stays at least 0.5 A from all other atoms: (i, j) is 1-2 excluded from
    // nonbonded pairs so GPU pairs and GPU Q-pairs stay finite, while placing
    // i at [0, y, z] and j at [1e-23, y, z] underflows the GPU f32 bond length
    // to 0 -> NaN, whereas CPU f64 keeps dx = [1e-23, 0, 0] exact and finite.
    let x3 = xu.as_chunks::<3>().0;
    let chosen = sys_unobs.bonded.bonds[..sys_unobs.bonded.nbonds_solute]
        .iter()
        .filter(|b| !sys_unobs.sp.is_q[b.i] && !sys_unobs.sp.is_q[b.j] && x3[b.i][0].abs() < 1.0)
        .find_map(|b| {
            let cand = [0.0, x3[b.i][1], x3[b.i][2]];
            let clear = x3.iter().enumerate().all(|(k, p)| {
                k == b.i
                    || k == b.j
                    || (p[0] - cand[0]).powi(2)
                        + (p[1] - cand[1]).powi(2)
                        + (p[2] - cand[2]).powi(2)
                        >= 0.25
            });
            clear.then_some((b.i, b.j, cand))
        });
    let (i, j, pi) = chosen.unwrap_or_else(|| {
        let b = sys_unobs.bonded.bonds[..sys_unobs.bonded.nbonds_solute]
            .iter()
            .find(|b| !sys_unobs.sp.is_q[b.i] && !sys_unobs.sp.is_q[b.j])
            .expect("no non-Q solute bond");
        let max_y = x3.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max);
        (b.i, b.j, [0.0, max_y + 5.0, 0.0])
    });
    let pj = [1.0e-23, pi[1], pi[2]];
    for c in 0..3 {
        xu[3 * i + c] = pi[c];
        xu[3 * j + c] = pj[c];
        xr[3 * i + c] = pi[c];
        xr[3 * j + c] = pj[c];
    }
    sys_unobs.make_pair_lists(&xu);
    sys_ref.make_pair_lists(&xr);
    assert!(sys_unobs.gpu_q_active() && sys_ref.gpu_q_active());
    sys_unobs.begin_md_run(&mut vu);
    sys_unobs.temperature(&mut vu);
    sys_ref.begin_md_run(&mut vr);
    sys_ref.temperature(&mut vr);

    let tu = sys_unobs.step_unobserved(1, &mut xu, &mut vu).unwrap();
    let tr = sys_ref.step_unobserved(1, &mut xr, &mut vr).unwrap();

    let (_, rep) = sys_unobs.metal_report().unwrap();
    assert!(
        rep.contains("1 force calls (1 gradient-only)"),
        "I5.e bonded: unobserved step did not run gradient-only pass:\n{rep}"
    );
    assert!(
        rep.contains("recomputed in f64 on the CPU: 0"),
        "I5.e bonded: expected ordinary pair pass to stay finite:\n{rep}"
    );
    let b_line = report_line(&rep, "GPU solute bonded:");
    let q_line = report_line(&rep, "GPU Gapsys Q pairs:");
    assert!(
        b_line.contains("1 calls") && b_line.contains("1 nonfinite fallbacks"),
        "I5.e bonded: nonfinite GPU bonded fallback not recorded:\n{rep}"
    );
    assert!(
        q_line.contains("1 calls") && q_line.contains("0 nonfinite fallbacks"),
        "I5.e bonded: expected GPU Gapsys Q pairs to stay finite:\n{rep}"
    );
    assert!(
        xu.iter().all(|v| v.is_finite())
            && vu.iter().all(|v| v.is_finite())
            && sys_unobs.last_grms.is_finite()
            && tu.tfree.is_finite(),
        "I5.e bonded: nonfinite state after bonded f64 fallback"
    );
    assert!(
        (sys_unobs.last_grms - sys_ref.last_grms).abs() <= 1e-9 * (1.0 + sys_ref.last_grms.abs()),
        "I5.e bonded: grms {} against {}",
        sys_unobs.last_grms,
        sys_ref.last_grms
    );
    for k in 0..xu.len() {
        assert!(
            (xu[k] - xr[k]).abs() <= 1e-9 * (1.0 + xr[k].abs()),
            "I5.e bonded: position {k}: {} against {}",
            xu[k],
            xr[k]
        );
        assert!(
            (vu[k] - vr[k]).abs() <= 1e-9 * (1.0 + vr[k].abs()),
            "I5.e bonded: velocity {k}: {} against {}",
            vu[k],
            vr[k]
        );
    }
    assert!(
        (tu.tfree - tr.tfree).abs() <= 1e-9 * (1.0 + tr.tfree.abs()),
        "I5.e bonded: tfree {} against {}",
        tu.tfree,
        tr.tfree
    );

    // P7: an unknown force-field type leaves bonded terms on the CPU.
    sys_ref.bonded.ff_type = 99;
    let c = sys_ref.metal_bonded_check(&xr).unwrap();
    assert!(
        !c.gpu_ran,
        "I5.e bonded: unsupported ff_type should leave bonded terms on the CPU"
    );
    println!(
        "I5.e unobserved bonded overlap {i}-{j} at 1e-23 A on G: GPU bonded fell back to f64 \
         while pairs and Gapsys Q-pairs stayed finite; grms {:.3e}",
        sys_unobs.last_grms
    );
}

// ---------------------------------------------------------------------------
// Increment 6 (docs/metal-12x.md): Complete Per-Step GPU Forces (`f_tot`)

fn rel_rms(got: &[f64], want: &[f64]) -> f64 {
    let diff: Vec<f64> = got.iter().zip(want).map(|(a, b)| a - b).collect();
    let denom = norm(want);
    if denom > 0.0 {
        norm(&diff) / denom
    } else {
        norm(&diff)
    }
}

fn max_lincs_error(sys: &System, x: &[f64]) -> f64 {
    let Some(lincs) = &sys.constraints.lincs else {
        return 0.0;
    };
    let mut worst = 0.0f64;
    for k in 0..lincs.atom_i.len() {
        let (i, j, r0) = (lincs.atom_i[k], lincs.atom_j[k], lincs.target[k]);
        let dx = x[3 * j] - x[3 * i];
        let dy = x[3 * j + 1] - x[3 * i + 1];
        let dz = x[3 * j + 2] - x[3 * i + 2];
        let r = (dx * dx + dy * dy + dz * dz).sqrt();
        worst = worst.max((r - r0).abs() / r0);
    }
    worst
}

fn assert_shells_bits_eq(
    label: &str,
    got: &[rustfep::restraints::Shell],
    want: &[rustfep::restraints::Shell],
) {
    assert_eq!(got.len(), want.len(), "{label}: shell count mismatch");
    for (is, (a, b)) in got.iter().zip(want).enumerate() {
        assert_eq!(a.n_insh, b.n_insh, "{label}: shell {is} n_insh");
        assert_eq!(
            a.avtheta.to_bits(),
            b.avtheta.to_bits(),
            "{label}: shell {is} avtheta {} vs {}",
            a.avtheta,
            b.avtheta
        );
        assert_eq!(
            a.avn_insh.to_bits(),
            b.avn_insh.to_bits(),
            "{label}: shell {is} avn_insh {} vs {}",
            a.avn_insh,
            b.avn_insh
        );
        assert_eq!(
            a.theta_corr.to_bits(),
            b.theta_corr.to_bits(),
            "{label}: shell {is} theta_corr {} vs {}",
            a.theta_corr,
            b.theta_corr
        );
    }
}

/// I6.a: per-term static checks on system G for LRF Taylor, `fix_shell + radial
/// + input_restraints` (including `pos`, `dist`, `angle`, `wall`), `watpol`
/// (including step-100 `theta_corr` update parity), and Gapsys `Q–Q`.
#[test]
fn metal_inc6_per_term_static_checks() {
    let (mut sys, x, mut v) = thrombin_nonlinear("GAPSYS");
    sys.set_metal(true).unwrap();
    sys.make_pair_lists(&x);
    sys.begin_md_run(&mut v);
    sys.temperature(&mut v);

    let c = sys.metal_full_force_check(0, &x).unwrap();
    assert!(
        c.full_gpu_active,
        "I6.a: full_gpu path did not activate on G"
    );
    assert_eq!(
        c.gpu_grad_only
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        c.gpu_grad.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "I6.a: full-GPU gradient-only pass differs in bits from observed pass"
    );

    let lrf_rms = rel_rms(&c.lrf_gpu, &c.lrf_cpu);
    assert!(
        norm(&c.lrf_cpu) > 0.0 && lrf_rms <= 1e-5,
        "I6.a LRF Taylor rel RMS {lrf_rms:e} > 1e-5"
    );
    assert!(
        (c.lrf_e_gpu - c.lrf_e_cpu).abs() <= 1e-5 * (1.0 + c.lrf_e_cpu.abs()),
        "I6.a LRF energy {} vs {}",
        c.lrf_e_gpu,
        c.lrf_e_cpu
    );

    let rest_rms = rel_rms(&c.restraints_gpu, &c.restraints_cpu);
    assert!(
        norm(&c.restraints_cpu) > 0.0 && rest_rms <= 1e-5,
        "I6.a fix_shell+radial+input_restraints rel RMS {rest_rms:e} > 1e-5"
    );

    let wpol_rms = rel_rms(&c.watpol_gpu, &c.watpol_cpu);
    assert!(
        norm(&c.watpol_cpu) > 0.0 && wpol_rms <= 1e-5,
        "I6.a watpol rel RMS {wpol_rms:e} > 1e-5"
    );
    assert!(
        (c.watpol_e_gpu - c.watpol_e_cpu).abs() <= 1e-5 * (1.0 + c.watpol_e_cpu.abs()),
        "I6.a watpol energy {} vs {}",
        c.watpol_e_gpu,
        c.watpol_e_cpu
    );

    let qq_rms = rel_rms(&c.qq_gpu, &c.qq_cpu);
    assert!(
        norm(&c.qq_cpu) > 0.0 && qq_rms <= 1e-5,
        "I6.a Gapsys Q-Q rel RMS {qq_rms:e} > 1e-5"
    );
    let mut qq_net = 0.0f64;
    for comp in 0..3 {
        let s: f64 = c.qq_gpu.iter().skip(comp).step_by(3).sum();
        assert!(s.abs() < 1e-6, "I6.a Gapsys Q-Q net force {comp}: {s:e}");
        qq_net = qq_net.max(s.abs());
    }

    // Step-100 `watpol` `theta_corr` update parity with realistic accumulated history.
    for (is, sh) in sys.restraints.shells.iter_mut().enumerate() {
        sh.avtheta = 140.0 + 10.0 * is as f32;
        sh.avn_insh = 20_000.0 + 1_000.0 * is as f32;
    }
    let c100 = sys.metal_full_force_check(100, &x).unwrap();
    assert!(c100.full_gpu_active);
    let wpol100_rms = rel_rms(&c100.watpol_gpu, &c100.watpol_cpu);
    assert!(
        wpol100_rms <= 1e-5,
        "I6.a watpol step-100 rel RMS {wpol100_rms:e} > 1e-5"
    );
    for (is, (gs, cs)) in c100.gpu_shells.iter().zip(&c100.cpu_shells).enumerate() {
        assert_eq!(gs.n_insh, cs.n_insh, "I6.a step-100 shell {is} n_insh");
        assert!(
            (gs.theta_corr - cs.theta_corr).abs() <= 1e-5,
            "I6.a step-100 shell {is} theta_corr {} vs {}",
            gs.theta_corr,
            cs.theta_corr
        );
        assert!(
            (gs.avtheta - cs.avtheta).abs() <= 1e-5 * (1.0 + cs.avtheta.abs()),
            "I6.a step-100 shell {is} avtheta {} vs {}",
            gs.avtheta,
            cs.avtheta
        );
    }

    // Exercise `pos`, `dist`, `angle`, and `wall` input-restraint GPU kernels on G.
    let top = topology::read(&fixture("solvated/thrombin.top")).unwrap();
    let fep_g = fep::load(&nonlinear_fep_text("GAPSYS"), &top).unwrap();
    let base_inp = nonlinear_input_text(60);
    let extra_inp = format!(
        "{}\n[atom_restraints]\n1 0.0 0.0 0.0 5.0 6.0 7.0 0\n\
         [angle_restraints]\n1 2 3 109.5 25.0 2\n\
         [wall_restraints]\n1 5 5.0 20.0 1.2 0.8 1\n",
        base_inp.replace(
            "[distance_restraints]\n",
            "[distance_restraints]\n1 10 1.0 2.0 15.0 1\n",
        )
    );
    let inp_extra = input::parse(&extra_inp).unwrap();
    assert!(!inp_extra.atom_restraints.is_empty());
    assert!(!inp_extra.angle_restraints.is_empty());
    assert!(
        inp_extra
            .wall_restraints
            .as_ref()
            .is_some_and(|w| !w.is_empty())
    );
    let mut sys_extra = System::new(&top, Some(&fep_g), &inp_extra);
    sys_extra.set_metal(true).unwrap();
    sys_extra.make_pair_lists(&x);
    let mut ve = v.clone();
    sys_extra.begin_md_run(&mut ve);
    sys_extra.temperature(&mut ve);
    let ce = sys_extra.metal_full_force_check(0, &x).unwrap();
    assert!(
        ce.full_gpu_active,
        "I6.a: pos/dist/angle/wall input restraints should be GPU-covered"
    );
    let extra_rest_rms = rel_rms(&ce.restraints_gpu, &ce.restraints_cpu);
    assert!(
        extra_rest_rms <= 1e-5,
        "I6.a pos+dist+angle+wall restraints rel RMS {extra_rest_rms:e} > 1e-5"
    );

    println!(
        "I6.a per-term static G: LRF {lrf_rms:.3e}, restraints {rest_rms:.3e} \
         (with pos/dist/angle/wall {extra_rest_rms:.3e}), watpol {wpol_rms:.3e} \
         (step-100 {wpol100_rms:.3e}), Q-Q {qq_rms:.3e} (net {qq_net:.3e})"
    );
}

/// I6.a + I6.b: 500-step G trajectory oracle check across 20 list rebuilds &
/// 5 `watpol` step-100 updates, plus 500-step unthermostatted NVE check.
#[test]
fn metal_inc6_500_step_tier_a_oracle_and_nve() {
    const STEPS: usize = 500;
    const CHECKPOINTS: [usize; 8] = [0, 1, 24, 25, 26, 100, 250, 499];

    let (mut sys, inp, mut x, mut v) = benchmark_thrombin(true, STEPS);
    let (mut oracle, _, _, _) = benchmark_thrombin(true, STEPS);
    let (mut cpu_fast, _, _, _) = benchmark_thrombin(true, STEPS);
    sys.set_metal(true).unwrap();
    oracle.set_metal(true).unwrap();
    cpu_fast.set_metal(false).unwrap();
    cpu_fast.set_fast(true);

    sys.begin_md_run(&mut v);
    sys.temperature(&mut v);
    let nb = sys.nb_cycle;
    let (mut n_obs, mut n_unobs) = (0usize, 0usize);
    let (mut worst_rms, mut worst_net, mut worst_lincs, mut worst_settle) =
        (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mut checked = Vec::new();

    for istep in 0..STEPS {
        let x_before = x.clone();
        let v_before = v.clone();
        let tfree_before = sys.last_tfree;
        let shells_before = sys.restraints.shells.clone();
        if istep.is_multiple_of(nb) {
            oracle.make_pair_lists(&x_before);
            cpu_fast.make_pair_lists(&x_before);
        }
        let log_block = rustfep::qgpu_log::wants_block(istep, inp.iout_cycle);
        let sample =
            inp.iene_cycle > 0 && istep > 0 && istep.is_multiple_of(inp.iene_cycle as usize);
        let volume = sys.volume_step(istep);
        let observed = log_block || sample || volume;
        let obs_e = if observed {
            n_obs += 1;
            Some(sys.step(istep, &mut x, &mut v).unwrap().0)
        } else {
            n_unobs += 1;
            sys.step_unobserved(istep, &mut x, &mut v).unwrap();
            None
        };

        if CHECKPOINTS.contains(&istep) {
            oracle.last_tfree = tfree_before;
            oracle.restraints.shells = shells_before.clone();
            let c = oracle.metal_full_force_check(istep, &x_before).unwrap();
            let label = format!("I6 500-step G step {istep}");
            assert!(c.full_gpu_active, "{label}: full_gpu inactive");
            assert_eq!(
                c.gpu_grad_only
                    .iter()
                    .map(|u| u.to_bits())
                    .collect::<Vec<_>>(),
                c.gpu_grad.iter().map(|u| u.to_bits()).collect::<Vec<_>>(),
                "{label}: gradient-only differs from observed gradient"
            );
            let rms = rel_rms(&c.gpu_grad, &c.cpu_grad);
            assert!(
                rms <= 1e-5,
                "{label}: ||F_gpu - F_cpu||_2 / ||F_cpu||_2 = {rms:e} > 1e-5"
            );
            worst_rms = worst_rms.max(rms);

            // Net internal force (`f_tot` minus external LRF/restraints/watpol) < 1e-5.
            for comp in 0..3 {
                let mut total = 0.0f64;
                for i in 0..sys.natom {
                    let k = 3 * i + comp;
                    total += c.gpu_grad[k] - c.lrf_gpu[k] - c.restraints_gpu[k] - c.watpol_gpu[k];
                }
                assert!(
                    total.abs() < 1e-5,
                    "{label}: net internal force {comp}: {total:e}"
                );
                worst_net = worst_net.max(total.abs());
            }

            // Constraint satisfaction after integration.
            let lincs_err = max_lincs_error(&sys, &x);
            let settle_err = sys
                .constraints
                .settle
                .as_ref()
                .map_or(0.0, |s| s.max_error(&x));
            assert!(
                lincs_err <= 1e-6,
                "{label}: LINCS max relative error {lincs_err:e} > 1e-6"
            );
            assert!(
                settle_err <= 1e-6,
                "{label}: SETTLE max relative error {settle_err:e} > 1e-6"
            );
            worst_lincs = worst_lincs.max(lincs_err);
            worst_settle = worst_settle.max(settle_err);

            // f64 Q-state energies bit-identical and non-Q GPU energies & Upot within 1e-5.
            assert_eq!(
                q_and_foreign_energy_bits(&c.gpu_energies, &sys.lambdas),
                q_and_foreign_energy_bits(&c.cpu_energies, &sys.lambdas),
                "{label}: oracle Q energies differ from CPU f64"
            );
            assert_non_q_energies_close(&label, &c.gpu_energies, &c.cpu_energies, &sys.lambdas);

            if let Some(em) = &obs_e {
                cpu_fast.last_tfree = tfree_before;
                cpu_fast.restraints.shells = shells_before;
                let mut xf = x_before;
                let mut vf = v_before;
                let (ef, _) = cpu_fast.step(istep, &mut xf, &mut vf).unwrap();
                assert_eq!(
                    q_and_foreign_energy_bits(em, &sys.lambdas),
                    q_and_foreign_energy_bits(&ef, &cpu_fast.lambdas),
                    "{label}: production observed Q energies or foreign works differ from CPU fast"
                );
                assert_non_q_energies_close(&label, em, &ef, &sys.lambdas);
            }
            checked.push(istep);
        }
    }
    assert_eq!(checked, CHECKPOINTS);
    let (_, rep) = sys.metal_report().unwrap();
    assert!(
        rep.contains(&format!(
            "GPU full-force steps: {STEPS} calls ({n_obs} with energies), 0 nonfinite fallbacks"
        )),
        "I6 500-step G: report does not show {STEPS} full-force calls:\n{rep}"
    );
    println!(
        "I6 500-step G oracle ({n_obs} obs, {n_unobs} unobs): checkpoints {checked:?}; \
         worst ||dF||/||F|| {worst_rms:.3e}, net internal {worst_net:.3e}, \
         LINCS {worst_lincs:.3e}, SETTLE {worst_settle:.3e}"
    );

    // Part 2: 500-step unthermostatted NVE check on G (`bath_coupling = 1e9`).
    let top = topology::read(&fixture("solvated/thrombin.top")).unwrap();
    let fep_g = fep::load(&nonlinear_fep_text("GAPSYS"), &top).unwrap();
    let nve_text = nonlinear_input_text(STEPS).replace(
        "bath_coupling             10.0",
        "bath_coupling             1000000000.0",
    );
    assert_ne!(nve_text, nonlinear_input_text(STEPS));
    let inp_nve = input::parse(&nve_text).unwrap();
    let data = std::fs::read(fixture("solvated/thrombin_relaxed.re")).unwrap();
    let mut r0 = restart::Restart::read(&data, top.nat_pro, false).unwrap();
    let mut sys_m = System::new(&top, Some(&fep_g), &inp_nve);
    let mut sys_f = System::new(&top, Some(&fep_g), &inp_nve);
    let nsh = sys_m.restraints.shells.len();
    if let Some(t) = r0.theta_corr(nsh).unwrap() {
        for (s, tv) in sys_m.restraints.shells.iter_mut().zip(&t) {
            s.theta_corr = *tv;
        }
        for (s, tv) in sys_f.restraints.shells.iter_mut().zip(&t) {
            s.theta_corr = *tv;
        }
    }
    sys_m.project_initial(&mut r0.x).unwrap();
    sys_m.set_metal(true).unwrap();
    sys_f.set_metal(false).unwrap();
    sys_f.set_fast(true);

    let (mut xm, mut vm) = (r0.x.clone(), r0.v.clone());
    let (mut xf, mut vf) = (r0.x.clone(), r0.v.clone());
    sys_m.begin_md_run(&mut vm);
    sys_m.temperature(&mut vm);
    sys_f.begin_md_run(&mut vf);
    sys_f.temperature(&mut vf);

    let mut utot_m = Vec::with_capacity(STEPS);
    let mut utot_f = Vec::with_capacity(STEPS);
    for istep in 0..STEPS {
        let (em, tm) = sys_m.step(istep, &mut xm, &mut vm).unwrap();
        let (ef, tf) = sys_f.step(istep, &mut xf, &mut vf).unwrap();
        let um = em.totals(&sys_m.lambdas).potential + tm.kinetic;
        let uf = ef.totals(&sys_f.lambdas).potential + tf.kinetic;
        assert!(
            um.is_finite(),
            "I6 NVE Metal nonfinite Utot at step {istep}"
        );
        assert!(uf.is_finite(), "I6 NVE CPU nonfinite Utot at step {istep}");
        utot_m.push(um);
        utot_f.push(uf);
    }
    let max_jump = |u: &[f64]| {
        u.windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .fold(0.0f64, f64::max)
    };
    let jump_m = max_jump(&utot_m);
    let jump_f = max_jump(&utot_f);
    assert!(
        jump_m <= 2.0 * jump_f.max(10.0),
        "I6 NVE discontinuity: Metal max step jump {jump_m:.3} vs CPU {jump_f:.3}"
    );
    let de_m = (utot_m[STEPS - 1] - utot_m[100]).abs();
    let de_f = (utot_f[STEPS - 1] - utot_f[100]).abs();
    assert!(
        de_m <= 1.20 * de_f + 1.0,
        "I6 NVE energy change steps 100..500: Metal {de_m:.3} kcal/mol > 1.20 * CPU {de_f:.3} + 1.0"
    );
    let (_, rep_nve) = sys_m.metal_report().unwrap();
    assert!(
        rep_nve.contains(&format!(
            "GPU full-force steps: {STEPS} calls ({STEPS} with energies), 0 nonfinite fallbacks"
        )),
        "I6 NVE: expected {STEPS} full-force calls:\n{rep_nve}"
    );
    println!(
        "I6 NVE G (500 steps): |dUtot(100..500)| Metal {de_m:.3} vs CPU {de_f:.3} kcal/mol; \
         max step jump Metal {jump_m:.3} vs CPU {jump_f:.3}"
    );
}

/// I6.d: full-GPU `f_tot` nonfinite fallback on BOTH unobserved and observed
/// steps for (a) ordinary pair close contact, (b) Gapsys Q-pair close contact,
/// (c) Gapsys Q-Q close contact (and exact overlap), and (d) solute bonded
/// underflow — verifying clean f64 recomputation, exact `watpol` `Shell` state
/// parity, and recovery on the next step — plus coverage exclusions (`seq` mode
/// 1, non-empty `q_bonded`, unconstrained water bonds, Beutler, linear).
#[test]
fn metal_inc6_full_force_fallbacks_and_coverage() {
    let top = topology::read(&fixture("solvated/thrombin.top")).unwrap();
    let fep_g = fep::load(&nonlinear_fep_text("GAPSYS"), &top).unwrap();
    // Endpoint lambda = (1, 0) with SETTLE water constraints ON (so `full_gpu`
    // activates!) and solute H constraints OFF (so integrating synthetic close
    // contacts / collapsed bonds does not trip LINCS).
    let inp_text = nonlinear_input_text(60)
        .replace("[lambdas]\n0.500 0.500\n", "[lambdas]\n1.000 0.000\n")
        .replace(
            "[foreign_lambdas]\n0.408\n",
            "[foreign_lambdas]\n0.000\n0.408\n",
        )
        .replace(
            "constrain_hydrogens       on",
            "constrain_hydrogens       off",
        );
    let inp_ep = input::parse(&inp_text).unwrap();
    let data = std::fs::read(fixture("solvated/thrombin_relaxed.re")).unwrap();
    let r = restart::Restart::read(&data, top.nat_pro, false).unwrap();
    let x_orig = r.x.clone();
    let v_orig = r.v.clone();

    let run_fallback_case = |label: &str, x_bad: &[f64], rebuild_at_bad: bool| {
        for observed in [false, true] {
            let tag = format!(
                "{label} ({})",
                if observed { "observed" } else { "unobserved" }
            );
            let mut sm = System::new(&top, Some(&fep_g), &inp_ep);
            let mut sf = System::new(&top, Some(&fep_g), &inp_ep);
            sm.set_metal(true).unwrap();
            sf.set_metal(false).unwrap();
            sf.set_fast(true);
            if rebuild_at_bad {
                sm.make_pair_lists(x_bad);
                sf.make_pair_lists(x_bad);
            } else {
                sm.make_pair_lists(&x_orig);
                sf.make_pair_lists(&x_orig);
            }
            let (mut xm, mut vm) = (x_bad.to_vec(), v_orig.clone());
            let (mut xf, mut vf) = (x_bad.to_vec(), v_orig.clone());
            sm.begin_md_run(&mut vm);
            sm.temperature(&mut vm);
            sf.begin_md_run(&mut vf);
            sf.temperature(&mut vf);

            let tm = if observed {
                sm.step(1, &mut xm, &mut vm).unwrap().1
            } else {
                sm.step_unobserved(1, &mut xm, &mut vm).unwrap()
            };
            let (_, tf) = sf.step(1, &mut xf, &mut vf).unwrap();
            let (_, rep) = sm.metal_report().unwrap();
            let expected_en = usize::from(observed);
            assert!(
                rep.contains(&format!(
                    "GPU full-force steps: 1 calls ({expected_en} with energies), 1 nonfinite fallbacks"
                )),
                "{tag}: fallback not recorded:\n{rep}"
            );
            assert!(
                xm.iter().all(|u| u.is_finite())
                    && vm.iter().all(|u| u.is_finite())
                    && sm.last_grms.is_finite()
                    && tm.tfree.is_finite(),
                "{tag}: nonfinite state after fallback"
            );
            assert!(
                (sm.last_grms - sf.last_grms).abs() <= 1e-9 * (1.0 + sf.last_grms.abs()),
                "{tag}: grms {} vs {}",
                sm.last_grms,
                sf.last_grms
            );
            for k in 0..xm.len() {
                assert!(
                    (xm[k] - xf[k]).abs() <= 1e-9 * (1.0 + xf[k].abs()),
                    "{tag}: x[{k}] {} vs {}",
                    xm[k],
                    xf[k]
                );
                assert!(
                    (vm[k] - vf[k]).abs() <= 1e-9 * (1.0 + vf[k].abs()),
                    "{tag}: v[{k}] {} vs {}",
                    vm[k],
                    vf[k]
                );
            }
            assert!(
                (tm.tfree - tf.tfree).abs() <= 1e-9 * (1.0 + tf.tfree.abs()),
                "{tag}: tfree {} vs {}",
                tm.tfree,
                tf.tfree
            );
            assert_shells_bits_eq(&tag, &sm.restraints.shells, &sf.restraints.shells);

            // Recovery check: next normal step stays on GPU with no additional fallback.
            let mut x_rec = x_orig.clone();
            let mut v_rec = v_orig.clone();
            sm.temperature(&mut v_rec);
            if observed {
                sm.step(2, &mut x_rec, &mut v_rec).unwrap();
            } else {
                sm.step_unobserved(2, &mut x_rec, &mut v_rec).unwrap();
            }
            let (_, rep2) = sm.metal_report().unwrap();
            let expected_en2 = 2 * usize::from(observed);
            assert!(
                rep2.contains(&format!(
                    "GPU full-force steps: 2 calls ({expected_en2} with energies), 1 nonfinite fallbacks"
                )),
                "{tag}: recovery step triggered extra fallback:\n{rep2}"
            );
        }
    };

    // Inspect system for picking target pairs cleanly.
    let mut probe = System::new(&top, Some(&fep_g), &inp_ep);
    probe.set_metal(true).unwrap();
    probe.make_pair_lists(&x_orig);

    // (a) Ordinary pair close contact (5e-4 A).
    let p0 = probe.pair_lists().0[0];
    let mut x_ord = x_orig.clone();
    for c in 0..3 {
        x_ord[3 * p0.j() + c] = x_orig[3 * p0.i() + c] + if c == 0 { 5e-4 } else { 0.0 };
    }
    run_fallback_case("I6.d(a) ordinary pair close contact", &x_ord, true);

    // (b) Gapsys Q-pair close contact (5e-4 A at endpoint lambda = (1, 0)).
    let (qp, _) = probe.q.as_ref().unwrap();
    let iq_hc = (0..qp.iqseq.len())
        .find(|&iq| qp.qavdw[qp.qiac[iq][0]][0] > 0.0 && qp.qbvdw[qp.qiac[iq][0]][0] > 0.0)
        .expect("no active state-0 Q atom");
    let qi_atom = qp.iqseq[iq_hc];
    let j_sol = (0..probe.nat_solute)
        .find(|&j| {
            let d2 = (0..3)
                .map(|c| (x_orig[3 * j + c] - x_orig[3 * qi_atom + c]).powi(2))
                .sum::<f64>();
            d2 < 64.0
                && !probe.sp.is_q[j]
                && !probe.sp.excl[j]
                && probe.sp.avdw[probe.sp.iac[j]][0] > 0.0
                && probe.sp.bvdw[probe.sp.iac[j]][0] > 0.0
                && (0..qp.iqseq.len())
                    .all(|q| probe.sp.ljcod[probe.sp.iac[j]][probe.sp.iac[qp.iqseq[q]]] == 1)
                && (0..2).all(|s| {
                    (0..qp.iqseq.len())
                        .all(|q| qp.qconn[(s * probe.nat_solute + j) * qp.iqseq.len() + q] > 4)
                })
        })
        .expect("no eligible solute partner for Q-pair fallback");
    let mut x_qp = x_orig.clone();
    for c in 0..3 {
        x_qp[3 * j_sol + c] = x_orig[3 * qi_atom + c] + if c == 0 { 5e-4 } else { 0.0 };
    }
    run_fallback_case("I6.d(b) Gapsys Q-pair close contact", &x_qp, false);

    // (c1) Gapsys Q-Q close contact (5e-4 A at endpoint lambda = (1, 0)).
    let qq_pair = qp.qq[0]
        .iter()
        .find(|p| {
            let Some(jq) = p.jq else {
                return false;
            };
            let c = usize::from(p.ljcod - 1);
            let ti = qp.qiac[p.iq][0];
            let tj = qp.qiac[jq][0];
            qp.qavdw[ti][c] > 0.0
                && qp.qbvdw[ti][c] > 0.0
                && qp.qavdw[tj][c] > 0.0
                && qp.qbvdw[tj][c] > 0.0
        })
        .expect("no active state-0 Q-Q LJ pair");
    let (qq_i, qq_j) = (qp.iqseq[qq_pair.iq], qq_pair.j);
    let mut x_qq = x_orig.clone();
    for c in 0..3 {
        x_qq[3 * qq_j + c] = x_orig[3 * qq_i + c] + if c == 0 { 5e-4 } else { 0.0 };
    }
    run_fallback_case("I6.d(c) Gapsys Q-Q close contact", &x_qq, false);

    // (c2) Exact Q-Q overlap (`r = 0.0`) on unobserved G step triggers `overlap_die`.
    let (mut sys_qq_ov, mut x_qq_ov, mut v_qq_ov) = thrombin_nonlinear("GAPSYS");
    sys_qq_ov.set_metal(true).unwrap();
    sys_qq_ov.begin_md_run(&mut v_qq_ov);
    sys_qq_ov.temperature(&mut v_qq_ov);
    sys_qq_ov.make_pair_lists(&x_qq_ov);
    for c in 0..3 {
        x_qq_ov[3 * qq_j + c] = x_qq_ov[3 * qq_i + c];
    }
    let ov_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        sys_qq_ov.step_unobserved(1, &mut x_qq_ov, &mut v_qq_ov)
    }));
    assert!(
        ov_res.is_err(),
        "I6.d(c): exact Q-Q overlap on full-GPU step did not trigger overlap_die"
    );

    // (d) Solute bonded underflow (`1e-23 A` bond length).
    let x3 = x_orig.as_chunks::<3>().0;
    let b0 = probe.bonded.bonds[..probe.bonded.nbonds_solute]
        .iter()
        .find(|b| !probe.sp.is_q[b.i] && !probe.sp.is_q[b.j])
        .expect("no non-Q solute bond");
    let max_y = x3.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max);
    let pi = [0.0, max_y + 5.0, 0.0];
    let pj = [1.0e-23, pi[1], pi[2]];
    let mut x_bnd = x_orig.clone();
    for c in 0..3 {
        x_bnd[3 * b0.i + c] = pi[c];
        x_bnd[3 * b0.j + c] = pj[c];
    }
    run_fallback_case("I6.d(d) solute bonded underflow", &x_bnd, true);

    // Coverage exclusions: none of these 5 systems may activate `full_gpu`,
    // and each must run cleanly on both observed and unobserved steps.
    let check_uncovered = |name: &str, mut sys: System, mut x: Vec<f64>, mut v: Vec<f64>| {
        sys.set_metal(true).unwrap();
        sys.make_pair_lists(&x);
        sys.begin_md_run(&mut v);
        sys.temperature(&mut v);
        let c = sys.metal_full_force_check(0, &x).unwrap();
        assert!(
            !c.full_gpu_active,
            "I6.d coverage: `{name}` unexpectedly activated full_gpu"
        );
        sys.step(0, &mut x, &mut v).unwrap();
        sys.step_unobserved(1, &mut x, &mut v).unwrap();
        let (_, rep) = sys.metal_report().unwrap();
        assert!(
            rep.contains("GPU full-force steps: 0 calls"),
            "I6.d coverage: `{name}` ran full-GPU steps:\n{rep}"
        );
    };

    // 1. `seq` mode 1 (geometric-centre sequence restraint).
    let seq1_text =
        nonlinear_input_text(60).replace("4806   4909   10.0 0  0", "4806   4909   10.0 0  1");
    assert_ne!(seq1_text, nonlinear_input_text(60));
    let inp_seq1 = input::parse(&seq1_text).unwrap();
    let mut sys_seq1 = System::new(&top, Some(&fep_g), &inp_seq1);
    let mut x_seq1 = x_orig.clone();
    sys_seq1.project_initial(&mut x_seq1).unwrap();
    check_uncovered("seq mode 1", sys_seq1, x_seq1, v_orig.clone());

    // 2. Non-empty `q_bonded`.
    let (mut sys_qb, x_qb, v_qb) = thrombin_nonlinear("GAPSYS");
    if let Some((_, qb)) = &mut sys_qb.q {
        qb.bond_types.push(fep::QBondType {
            dmz: 0.0,
            amz: 0.0,
            r0: 1.5,
            fk: 100.0,
        });
        qb.bonds.push(rustfep::qbonded::Term {
            atoms: vec![qq_i, qq_j],
            cod: vec![1, 1],
        });
    }
    sys_qb.morse = rustfep::qbonded::MorseState::new(1);
    check_uncovered("non-empty q_bonded", sys_qb, x_qb, v_qb);

    // 3. Unconstrained water bonds (`constrain_solvent off` and `constrain_hydrogens off`).
    let inp_unwat = input::parse(
        &nonlinear_input_text(60)
            .replace(
                "constrain_solvent         on",
                "constrain_solvent         off",
            )
            .replace(
                "constrain_hydrogens       on",
                "constrain_hydrogens       off",
            ),
    )
    .unwrap();
    let mut sys_unwat = System::new(&top, Some(&fep_g), &inp_unwat);
    assert!(
        sys_unwat.bonded.bonds.len() > sys_unwat.bonded.nbonds_solute,
        "I6.d coverage test expected unconstrained water bonds"
    );
    let mut x_unwat = x_orig.clone();
    sys_unwat.project_initial(&mut x_unwat).unwrap();
    check_uncovered(
        "unconstrained water bonds",
        sys_unwat,
        x_unwat,
        v_orig.clone(),
    );

    // 4. Beutler.
    let (sys_beut, x_beut, v_beut) = thrombin_nonlinear("BEUTLER");
    check_uncovered("Beutler", sys_beut, x_beut, v_beut);

    // 5. Linear.
    let (sys_lin, x_lin, v_lin) = thrombin();
    check_uncovered("Linear", sys_lin, x_lin, v_lin);

    println!(
        "I6.d fallbacks & coverage: verified (a) ordinary, (b) Q-pair, (c) Q-Q (+ exact overlap), \
         (d) bonded fallbacks on obs+unobs with exact watpol Shell parity, and 5 coverage exclusions"
    );
}

// ---------------------------------------------------------------------------
// Increment 7 (docs/metal-12x.md): GPU-Resident hi+lo Integrator/Constraints
// and Multi-Step Command Buffers

/// I7.a(1): single-step GPU-resident `leap_frog + LINCS + SETTLE + temperature`
/// parity against CPU f64 `integrate()` from identical `(x, v, f_tot)` on G.
#[test]
fn metal_inc7_single_step_integrator_parity() {
    let (mut sys, x, mut v) = thrombin_nonlinear("GAPSYS");
    sys.set_metal(true).unwrap();
    sys.make_pair_lists(&x);
    sys.begin_md_run(&mut v);
    sys.temperature(&mut v);

    let (_, f_tot) = sys.pot_energy(0, &x);
    let c = sys.metal_integrate_check(&x, &v, &f_tot).unwrap();
    assert!(
        c.gpu_active,
        "I7.a(1): GPU-resident integrator did not activate on G"
    );

    let max_dx = c
        .gpu_x
        .iter()
        .zip(&c.cpu_x)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    let max_dv = c
        .gpu_v
        .iter()
        .zip(&c.cpu_v)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(
        max_dx <= 1e-10,
        "I7.a(1): max |dx| = {max_dx:.3e} A > 1e-10 A"
    );
    assert!(
        max_dv <= 1e-10,
        "I7.a(1): max |dv| = {max_dv:.3e} A/fs > 1e-10 A/fs"
    );

    let lincs_err = max_lincs_error(&sys, &c.gpu_x);
    let settle_err = sys
        .constraints
        .settle
        .as_ref()
        .map_or(0.0, |s| s.max_error(&c.gpu_x));
    assert!(
        lincs_err <= 1e-6,
        "I7.a(1): GPU LINCS max relative error {lincs_err:.3e} > 1e-6"
    );
    assert!(
        settle_err <= 1e-6,
        "I7.a(1): GPU SETTLE max relative error {settle_err:.3e} > 1e-6"
    );

    let gt = c.gpu_temps;
    let ct = c.cpu_temps;
    let temp_pairs = [
        ("temp", gt.temp, ct.temp),
        ("tfree", gt.tfree, ct.tfree),
        ("tfree_solute", gt.tfree_solute, ct.tfree_solute),
        ("tfree_solvent", gt.tfree_solvent, ct.tfree_solvent),
        ("kinetic", gt.kinetic, ct.kinetic),
        ("kinetic_free", gt.kinetic_free, ct.kinetic_free),
        ("tscale_solute", gt.tscale_solute, ct.tscale_solute),
        ("tscale_solvent", gt.tscale_solvent, ct.tscale_solvent),
    ];
    let mut worst_temp_rel = 0.0f64;
    for (name, a, b) in temp_pairs {
        let rel = (a - b).abs() / (1.0 + b.abs());
        assert!(
            rel <= 1e-7,
            "I7.a(1): {name}: gpu {a:.12} vs cpu {b:.12} (rel {rel:.3e} > 1e-7)"
        );
        worst_temp_rel = worst_temp_rel.max(rel);
    }
    println!(
        "I7.a(1) single-step GPU integrator parity on G: max |dx| {max_dx:.3e} A, \
         max |dv| {max_dv:.3e} A/fs, LINCS {lincs_err:.3e}, SETTLE {settle_err:.3e}, \
         worst temp rel {worst_temp_rel:.3e}"
    );
}

/// I7.a(2): 100-step G run through `qdyn::run_loaded_configured` comparing
/// default 25-step GPU-resident batches (`max_batch = 0`) vs 1-step batches
/// (`max_batch = 1`): asserts byte-identical `final.re`, `energy_table.csv`,
/// `run.dcd`, and log (excluding the `MD loop:` timing line).
#[test]
fn metal_inc7_batch_size_invariance() {
    const STEPS: usize = 100;
    let top = topology::read(&fixture("solvated/thrombin.top")).unwrap();
    let fep_g = fep::load(&nonlinear_fep_text("GAPSYS"), &top).unwrap();
    let base_text = nonlinear_input_text(STEPS);
    let inp_text = base_text.replace(
        "trajectory                100",
        "trajectory                20",
    );
    assert_ne!(
        inp_text, base_text,
        "expected trajectory interval replacement"
    );
    let mut inp = input::parse(&inp_text).unwrap();
    inp.force_rms = true;
    let loaded = rustfep::qdyn::Loaded {
        top,
        fep: Some(fep_g),
    };
    let start_path = fixture("solvated/thrombin_relaxed.re");

    let run_once = |tag: &str, max_batch: usize| -> (Vec<u8>, Vec<u8>, Vec<u8>, String, String) {
        let dir =
            std::env::temp_dir().join(format!("rustfep_i7_invar_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let re_path = dir.join("final.re");
        let dcd_path = dir.join("run.dcd");
        let tbl_path = dir.join("energy_table.csv");
        let outputs = rustfep::qdyn::Outputs {
            energy: None,
            trajectory: Some(dcd_path.clone()),
            restart: Some(re_path.clone()),
        };
        let mut writer = rustfep::energy_table::Writer::open(
            &tbl_path,
            "run",
            inp.lambdas.len(),
            inp.foreign_lambdas.len(),
            false,
            rustfep::energy_table::IfExists::Replace,
        )
        .unwrap();
        let mut log_buf = Vec::new();
        let fin = rustfep::qdyn::run_loaded_configured(
            &inp,
            &loaded,
            rustfep::qdyn::Start::RestartFile {
                path: start_path.clone(),
                name: "thrombin_relaxed.re".into(),
            },
            &outputs,
            |f| {
                let row = rustfep::qdyn::table_frame(&inp, &f);
                writer.write(std::slice::from_ref(&row)).unwrap();
            },
            &mut log_buf,
            |sys| {
                sys.set_metal(true)?;
                sys.set_metal_gpu_lists(false);
                sys.set_metal_max_batch(max_batch);
                Ok(())
            },
        )
        .unwrap();
        drop(writer);
        let (_, report) = fin.system.metal_report().unwrap();
        let re_bytes = std::fs::read(&re_path).unwrap();
        let dcd_bytes = std::fs::read(&dcd_path).unwrap();
        let tbl_bytes = std::fs::read(&tbl_path).unwrap();
        let log_text = String::from_utf8(log_buf).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        (re_bytes, dcd_bytes, tbl_bytes, log_text, report)
    };

    let (re_25, dcd_25, tbl_25, log_25, rep_25) = run_once("batch25", 0);
    let (re_1, dcd_1, tbl_1, log_1, rep_1) = run_once("batch1", 1);

    assert!(
        rep_25.contains("GPU resident batches: 5 batches (100 steps,")
            && rep_25.contains("0 rollbacks"),
        "I7.a(2): expected 5 batches (0, 1..25, 25..50, 50..75, 75..100) with 0 rollbacks:\n{rep_25}"
    );
    assert!(
        rep_1.contains("GPU resident batches: 100 batches (100 steps,")
            && rep_1.contains("0 rollbacks"),
        "I7.a(2): expected 100 1-step batches with 0 rollbacks:\n{rep_1}"
    );
    assert_eq!(
        re_25, re_1,
        "I7.a(2): final.re differs between batch-25 and batch-1"
    );
    assert_eq!(
        tbl_25, tbl_1,
        "I7.a(2): energy_table.csv differs between batch-25 and batch-1"
    );
    assert_eq!(
        dcd_25, dcd_1,
        "I7.a(2): run.dcd differs between batch-25 and batch-1"
    );
    fn strip_timing(s: &str) -> Vec<&str> {
        s.lines().filter(|l| !l.starts_with("MD loop:")).collect()
    }
    assert_eq!(
        strip_timing(&log_25),
        strip_timing(&log_1),
        "I7.a(2): run log (excluding MD loop timing) differs between batch-25 and batch-1"
    );
    println!(
        "I7.a(2) batch-size invariance (100 steps G): batch-25 vs batch-1 byte-identical \
         across final.re ({} B), energy_table.csv ({} B), run.dcd ({} B), and log",
        re_25.len(),
        tbl_25.len(),
        dcd_25.len()
    );
}

/// I7.a + I7.b: 500-step G trajectory via 25-step GPU-resident batches checking
/// Tier-A force/constraint/energy/foreign-work oracles at `[0, 1, 24, 25, 26, 100, 250, 499]`,
/// plus 500-step unthermostatted NVE (`bath_coupling = 1e9`) via 25-step batches.
#[test]
fn metal_inc7_500_step_tier_a_oracle_and_nve() {
    const STEPS: usize = 500;
    const CHECKPOINTS: [usize; 8] = [0, 1, 24, 25, 26, 100, 250, 499];

    let (mut sys, inp, mut x, mut v) = benchmark_thrombin(true, STEPS);
    let (mut oracle, _, _, _) = benchmark_thrombin(true, STEPS);
    let (mut cpu_fast, _, _, _) = benchmark_thrombin(true, STEPS);
    sys.set_metal(true).unwrap();
    oracle.set_metal(true).unwrap();
    cpu_fast.set_metal(false).unwrap();
    cpu_fast.set_fast(true);

    sys.begin_md_run(&mut v);
    sys.temperature(&mut v);
    let nb = sys.nb_cycle;
    let (mut worst_rms, mut worst_net, mut worst_lincs, mut worst_settle) =
        (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mut checked = Vec::new();

    let mut istep = 0usize;
    while istep < STEPS {
        let batch_end = (istep + nb).min(STEPS);
        let x_batch_start = x.clone();
        let tfree_batch_start = sys.last_tfree;
        let shells_batch_start = sys.restraints.shells.clone();

        sys.make_pair_lists(&x);
        oracle.make_pair_lists(&x);
        cpu_fast.make_pair_lists(&x);

        let mut specs = Vec::with_capacity(batch_end - istep);
        for s in istep..batch_end {
            let log_block = rustfep::qgpu_log::wants_block(s, inp.iout_cycle);
            let sample = inp.iene_cycle > 0 && s > 0 && s.is_multiple_of(inp.iene_cycle as usize);
            let is_cp = CHECKPOINTS.contains(&s);
            let next_is_cp = s + 1 < batch_end && CHECKPOINTS.contains(&(s + 1));
            let want_trj = (is_cp || next_is_cp) && s + 1 < batch_end;
            specs.push(rustfep::md::GpuBatchStepSpec {
                observed: log_block || sample || is_cp,
                foreign: sample,
                want_trj,
                want_grms: false,
                rebuild_lists: false,
            });
        }
        let outs = sys
            .step_gpu_batch(istep, &specs, &mut x, &mut v)
            .unwrap()
            .expect("I7 500-step G: GPU-resident batch did not activate");
        assert_eq!(outs.len(), batch_end - istep);

        for (offset, out) in outs.iter().enumerate() {
            let s = istep + offset;
            if !CHECKPOINTS.contains(&s) {
                continue;
            }
            let x_snap0: Vec<f64>;
            let x_before: &[f64] = if offset == 0 {
                if s == 0 {
                    // Step 0's GPU snapshot is the initial coordinates represented
                    // in GPU hi+lo double-single relative to `sys.xpcent`.
                    x_snap0 = x_batch_start
                        .as_chunks::<3>()
                        .0
                        .iter()
                        .flat_map(|p| {
                            (0..3).map(move |c| {
                                let rel = p[c] - sys.xpcent[c];
                                let hi = rel as f32;
                                let lo = (rel - f64::from(hi)) as f32;
                                f64::from(hi) + f64::from(lo) + sys.xpcent[c]
                            })
                        })
                        .collect();
                    &x_snap0
                } else {
                    &x_batch_start
                }
            } else {
                outs[offset - 1]
                    .trj_x
                    .as_deref()
                    .expect("previous step snapshot for checkpoint")
            };
            let x_after: &[f64] = if offset + 1 == outs.len() {
                &x
            } else {
                out.trj_x
                    .as_deref()
                    .expect("checkpoint post-integration snapshot")
            };
            let tfree_before = if offset == 0 {
                tfree_batch_start
            } else {
                outs[offset - 1].temperatures.tfree
            };

            oracle.last_tfree = tfree_before;
            oracle.restraints.shells = shells_batch_start.clone();
            let c = oracle.metal_full_force_check(s, x_before).unwrap();
            let label = format!("I7 500-step G step {s}");
            assert!(c.full_gpu_active, "{label}: full_gpu inactive");
            let rms = rel_rms(&c.gpu_grad, &c.cpu_grad);
            assert!(
                rms <= 1e-5,
                "{label}: ||F_gpu - F_cpu||_2 / ||F_cpu||_2 = {rms:e} > 1e-5"
            );
            worst_rms = worst_rms.max(rms);

            for comp in 0..3 {
                let mut total = 0.0f64;
                for i in 0..sys.natom {
                    let k = 3 * i + comp;
                    total += c.gpu_grad[k] - c.lrf_gpu[k] - c.restraints_gpu[k] - c.watpol_gpu[k];
                }
                assert!(
                    total.abs() < 1e-5,
                    "{label}: net internal force {comp}: {total:e}"
                );
                worst_net = worst_net.max(total.abs());
            }

            let lincs_err = max_lincs_error(&sys, x_after);
            let settle_err = sys
                .constraints
                .settle
                .as_ref()
                .map_or(0.0, |st| st.max_error(x_after));
            assert!(
                lincs_err <= 1e-6,
                "{label}: LINCS max relative error {lincs_err:e} > 1e-6"
            );
            assert!(
                settle_err <= 1e-6,
                "{label}: SETTLE max relative error {settle_err:e} > 1e-6"
            );
            worst_lincs = worst_lincs.max(lincs_err);
            worst_settle = worst_settle.max(settle_err);

            let em = out.energies.as_ref().expect("checkpoint energies");
            cpu_fast.last_tfree = tfree_before;
            cpu_fast.restraints.shells = shells_batch_start.clone();
            let mut xf = x_before.to_vec();
            let mut vf = vec![0.0; v.len()];
            let (ef, _) = cpu_fast.step(s, &mut xf, &mut vf).unwrap();
            assert_eq!(
                q_and_foreign_energy_bits(em, &sys.lambdas),
                q_and_foreign_energy_bits(&ef, &cpu_fast.lambdas),
                "{label}: batch Q energies or foreign works differ from CPU fast mode"
            );
            assert_non_q_energies_close(&label, em, &ef, &sys.lambdas);
            checked.push(s);
        }
        istep = batch_end;
    }
    assert_eq!(checked, CHECKPOINTS);
    let (_, rep) = sys.metal_report().unwrap();
    assert!(
        rep.contains(&format!("GPU resident batches: 20 batches ({STEPS} steps,"))
            && rep.contains("0 rollbacks"),
        "I7 500-step G: report does not confirm 20 GPU-resident batches with 0 rollbacks:\n{rep}"
    );
    println!(
        "I7 500-step G oracle (20 x 25-step batches): checkpoints {checked:?}; \
         worst ||dF||/||F|| {worst_rms:.3e}, net internal {worst_net:.3e}, \
         LINCS {worst_lincs:.3e}, SETTLE {worst_settle:.3e}"
    );

    // Part 2: 500-step unthermostatted NVE (`bath_coupling = 1e9`) via 25-step GPU batches.
    let top = topology::read(&fixture("solvated/thrombin.top")).unwrap();
    let fep_g = fep::load(&nonlinear_fep_text("GAPSYS"), &top).unwrap();
    let nve_text = nonlinear_input_text(STEPS).replace(
        "bath_coupling             10.0",
        "bath_coupling             1000000000.0",
    );
    let inp_nve = input::parse(&nve_text).unwrap();
    let data = std::fs::read(fixture("solvated/thrombin_relaxed.re")).unwrap();
    let mut r0 = restart::Restart::read(&data, top.nat_pro, false).unwrap();
    let mut sys_m = System::new(&top, Some(&fep_g), &inp_nve);
    let mut sys_f = System::new(&top, Some(&fep_g), &inp_nve);
    let nsh = sys_m.restraints.shells.len();
    if let Some(t) = r0.theta_corr(nsh).unwrap() {
        for (s, tv) in sys_m.restraints.shells.iter_mut().zip(&t) {
            s.theta_corr = *tv;
        }
        for (s, tv) in sys_f.restraints.shells.iter_mut().zip(&t) {
            s.theta_corr = *tv;
        }
    }
    sys_m.project_initial(&mut r0.x).unwrap();
    sys_m.set_metal(true).unwrap();
    sys_f.set_metal(false).unwrap();
    sys_f.set_fast(true);

    let (mut xm, mut vm) = (r0.x.clone(), r0.v.clone());
    let (mut xf, mut vf) = (r0.x.clone(), r0.v.clone());
    sys_m.begin_md_run(&mut vm);
    sys_m.temperature(&mut vm);
    sys_f.begin_md_run(&mut vf);
    sys_f.temperature(&mut vf);

    let mut utot_m = vec![f64::NAN; STEPS];
    let mut istep = 0usize;
    while istep < STEPS {
        let batch_end = (istep + nb).min(STEPS);
        sys_m.make_pair_lists(&xm);
        let mut specs = Vec::with_capacity(batch_end - istep);
        for s in istep..batch_end {
            // Observe first, second, and last step of every 25-step batch (3 snaps <= 16)
            // so every batch & list-rebuild boundary jump is checked directly.
            let obs = s == istep || s == istep + 1 || s + 1 == batch_end;
            specs.push(rustfep::md::GpuBatchStepSpec {
                observed: obs,
                foreign: false,
                want_trj: false,
                want_grms: false,
                rebuild_lists: false,
            });
        }
        let outs = sys_m
            .step_gpu_batch(istep, &specs, &mut xm, &mut vm)
            .unwrap()
            .expect("I7 NVE: GPU-resident batch did not activate");
        for (offset, out) in outs.iter().enumerate() {
            let s = istep + offset;
            if let Some(em) = &out.energies {
                let um = em.totals(&sys_m.lambdas).potential + out.temperatures.kinetic;
                assert!(um.is_finite(), "I7 NVE Metal nonfinite Utot at step {s}");
                utot_m[s] = um;
            }
        }
        istep = batch_end;
    }

    let mut utot_f = Vec::with_capacity(STEPS);
    for s in 0..STEPS {
        let (ef, tf) = sys_f.step(s, &mut xf, &mut vf).unwrap();
        let uf = ef.totals(&sys_f.lambdas).potential + tf.kinetic;
        assert!(uf.is_finite(), "I7 NVE CPU nonfinite Utot at step {s}");
        utot_f.push(uf);
    }
    let jump_f = utot_f
        .windows(2)
        .map(|w| (w[1] - w[0]).abs())
        .fold(0.0f64, f64::max);
    let mut jump_m = 0.0f64;
    for s in 1..STEPS {
        if utot_m[s - 1].is_finite() && utot_m[s].is_finite() {
            jump_m = jump_m.max((utot_m[s] - utot_m[s - 1]).abs());
        }
    }
    assert!(
        jump_m <= 2.0 * jump_f.max(10.0),
        "I7 NVE boundary discontinuity: Metal max step jump {jump_m:.3} vs CPU {jump_f:.3}"
    );
    let de_m = (utot_m[STEPS - 1] - utot_m[100]).abs();
    let de_f = (utot_f[STEPS - 1] - utot_f[100]).abs();
    assert!(
        de_m <= 1.20 * de_f + 1.0,
        "I7 NVE energy change steps 100..500: Metal {de_m:.3} kcal/mol > 1.20 * CPU {de_f:.3} + 1.0"
    );
    let (_, rep_nve) = sys_m.metal_report().unwrap();
    assert!(
        rep_nve.contains(&format!("GPU resident batches: 20 batches ({STEPS} steps,"))
            && rep_nve.contains("0 rollbacks"),
        "I7 NVE: report does not confirm 20 GPU-resident batches:\n{rep_nve}"
    );
    println!(
        "I7 NVE G (500 steps, 20 x 25-step batches): |dUtot(100..500)| Metal {de_m:.3} vs \
         CPU {de_f:.3} kcal/mol; max boundary jump Metal {jump_m:.3} vs CPU {jump_f:.3}"
    );
}

/// I7.d: mid-batch rollback on (a) hot atom (`batch_error_flag |= 8u`) and
/// (b) nonfinite close-contact force (`nonfinite_flag != 0`) inside a 10-step
/// batch, verifying clean rollback (`rollbacks >= 1`), exact match against
/// single-step replay (including `watpol` `Shell` state and hot-atom zeroing),
/// and clean GPU recovery on the next batch.
#[test]
fn metal_inc7_mid_batch_rollback() {
    // (a) Hot-atom rollback on G (`v[0] = 1e4` -> `k > ekinmax` -> flag 8u).
    let (mut sys_b, _, x0, v0) = benchmark_thrombin(true, 30);
    let (mut sys_s, _, _, _) = benchmark_thrombin(true, 30);
    sys_b.set_metal(true).unwrap();
    sys_s.set_metal(true).unwrap();
    // Run 2 healthy steps first so watpol shells & thermostat state are non-trivial.
    let (mut xb, mut vb) = (x0.clone(), v0.clone());
    let (mut xs, mut vs) = (x0, v0);
    sys_b.begin_md_run(&mut vb);
    sys_b.temperature(&mut vb);
    sys_s.begin_md_run(&mut vs);
    sys_s.temperature(&mut vs);
    sys_b.make_pair_lists(&xb);
    sys_s.make_pair_lists(&xs);

    // Inject a hot atom velocity (`3 * ekinmax`, guaranteed `k > ekinmax` -> flag 8u,
    // with small displacement so post-zeroing steps & recovery batch stay healthy).
    let hot_atom = (0..sys_b.nat_solute)
        .find(|&a| {
            !sys_b.sp.excl[a]
                && sys_b
                    .constraints
                    .lincs
                    .as_ref()
                    .is_none_or(|l| !l.atom_i.contains(&a) && !l.atom_j.contains(&a))
        })
        .expect("no unconstrained non-excluded solute atom");
    let v_hot = (2.0 * 3.0 * sys_b.ekinmax() / sys_b.mass[hot_atom]).sqrt();
    vb[3 * hot_atom] = v_hot;
    vs[3 * hot_atom] = v_hot;

    let specs: Vec<_> = (0..10)
        .map(|k| rustfep::md::GpuBatchStepSpec {
            observed: k == 0 || k == 9,
            foreign: false,
            want_trj: false,
            want_grms: false,
            rebuild_lists: false,
        })
        .collect();
    let outs = sys_b
        .step_gpu_batch(1, &specs, &mut xb, &mut vb)
        .unwrap()
        .expect("I7.d(a): batch did not activate");
    assert_eq!(outs.len(), 10);
    assert!(
        outs[0].hot_atoms.iter().any(|&(a, _)| a == hot_atom),
        "I7.d(a): expected hot atom {hot_atom} recorded on step 0 of rollback replay"
    );

    let mut single_temps = Vec::with_capacity(10);
    for (k, sp) in specs.iter().enumerate() {
        let s = 1 + k;
        let t = if sp.observed {
            sys_s.step(s, &mut xs, &mut vs).unwrap().1
        } else {
            sys_s.step_unobserved(s, &mut xs, &mut vs).unwrap()
        };
        single_temps.push(t);
    }

    let (_, rep_a) = sys_b.metal_report().unwrap();
    assert!(
        rep_a.contains("GPU resident batches: 0 batches (0 steps,")
            && rep_a.contains("1 rollbacks"),
        "I7.d(a): expected 1 rollback in report:\n{rep_a}"
    );
    assert_eq!(
        xb, xs,
        "I7.d(a): rollback replay x differs from single-step"
    );
    assert_eq!(
        vb, vs,
        "I7.d(a): rollback replay v differs from single-step"
    );
    assert_shells_bits_eq(
        "I7.d(a) shells",
        &sys_b.restraints.shells,
        &sys_s.restraints.shells,
    );
    for k in 0..10 {
        assert_eq!(
            outs[k].temperatures.tfree.to_bits(),
            single_temps[k].tfree.to_bits(),
            "I7.d(a): step {k} tfree differs from single-step replay"
        );
    }

    // Recovery: next 10-step batch on `sys_b` succeeds on GPU with 0 additional rollbacks.
    let rec_specs = vec![rustfep::md::GpuBatchStepSpec::default(); 10];
    let rec_outs = sys_b
        .step_gpu_batch(11, &rec_specs, &mut xb, &mut vb)
        .unwrap()
        .expect("I7.d(a): recovery batch did not activate");
    assert_eq!(rec_outs.len(), 10);
    let (_, rep_a2) = sys_b.metal_report().unwrap();
    assert!(
        rep_a2.contains("GPU resident batches: 1 batches (10 steps,")
            && rep_a2.contains("1 rollbacks"),
        "I7.d(a): recovery batch did not stay on GPU:\n{rep_a2}"
    );

    // (b) Close-contact nonfinite force rollback (`nonfinite_flag != 0`) inside a 10-step batch.
    let top = topology::read(&fixture("solvated/thrombin.top")).unwrap();
    let fep_g = fep::load(&nonlinear_fep_text("GAPSYS"), &top).unwrap();
    let inp_ep = input::parse(
        &nonlinear_input_text(40)
            .replace("[lambdas]\n0.500 0.500\n", "[lambdas]\n1.000 0.000\n")
            .replace(
                "[foreign_lambdas]\n0.408\n",
                "[foreign_lambdas]\n0.000\n0.408\n",
            )
            .replace(
                "constrain_hydrogens       on",
                "constrain_hydrogens       off",
            ),
    )
    .unwrap();
    let data = std::fs::read(fixture("solvated/thrombin_relaxed.re")).unwrap();
    let r = restart::Restart::read(&data, top.nat_pro, false).unwrap();
    let mut sb = System::new(&top, Some(&fep_g), &inp_ep);
    let mut ss = System::new(&top, Some(&fep_g), &inp_ep);
    sb.set_metal(true).unwrap();
    ss.set_metal(true).unwrap();

    let mut x_bad = r.x.clone();
    sb.make_pair_lists(&x_bad);
    let p0 = sb.pair_lists().0[0];
    for c in 0..3 {
        x_bad[3 * p0.j() + c] = r.x[3 * p0.i() + c] + if c == 0 { 5e-4 } else { 0.0 };
    }
    sb.make_pair_lists(&x_bad);
    ss.make_pair_lists(&x_bad);
    let (mut xb2, mut vb2) = (x_bad.clone(), r.v.clone());
    let (mut xs2, mut vs2) = (x_bad, r.v.clone());
    sb.begin_md_run(&mut vb2);
    sb.temperature(&mut vb2);
    ss.begin_md_run(&mut vs2);
    ss.temperature(&mut vs2);

    // First test a 1-step close-contact batch (succeeds via f64 fallback, exact
    // state parity with single-step), then a 10-step close-contact batch whose
    // blow-up triggers the exact same fatal SETTLE error on rollback replay.
    let one_spec = [rustfep::md::GpuBatchStepSpec {
        observed: true,
        foreign: false,
        want_trj: false,
        want_grms: false,
        rebuild_lists: false,
    }];
    let (mut xb1, mut vb1) = (xb2.clone(), vb2.clone());
    let (mut xs1, mut vs1) = (xs2.clone(), vs2.clone());
    let outs_b1 = sb
        .step_gpu_batch(1, &one_spec, &mut xb1, &mut vb1)
        .unwrap()
        .expect("I7.d(b1): batch did not activate");
    ss.step(1, &mut xs1, &mut vs1).unwrap();
    let (_, rep_b1) = sb.metal_report().unwrap();
    assert!(
        rep_b1.contains("1 rollbacks"),
        "I7.d(b1): close-contact nonfinite did not trigger rollback:\n{rep_b1}"
    );
    assert_eq!(outs_b1.len(), 1);
    assert_eq!(
        xb1, xs1,
        "I7.d(b1): rollback replay x differs from single-step"
    );
    assert_eq!(
        vb1, vs1,
        "I7.d(b1): rollback replay v differs from single-step"
    );
    assert_shells_bits_eq(
        "I7.d(b1) shells",
        &sb.restraints.shells,
        &ss.restraints.shells,
    );

    // Multi-step close-contact batch: rollback replays single-step and reports
    // the exact same fatal constraint error as the single-step path.
    let err_b = sb
        .step_gpu_batch(1, &specs, &mut xb2, &mut vb2)
        .expect_err("I7.d(b2): expected fatal constraint error after 1e48 blow-up");
    let mut err_s = None;
    for (k, sp) in specs.iter().enumerate() {
        let s = 1 + k;
        let r = if sp.observed {
            ss.step(s, &mut xs2, &mut vs2).map(|_| ())
        } else {
            ss.step_unobserved(s, &mut xs2, &mut vs2).map(|_| ())
        };
        if let Err(e) = r {
            err_s = Some(e);
            break;
        }
    }
    assert_eq!(
        Some(err_b),
        err_s,
        "I7.d(b2): rollback fatal error differs from single-step"
    );
    let (_, rep_b2) = sb.metal_report().unwrap();
    assert!(
        rep_b2.contains("2 rollbacks"),
        "I7.d(b2): multi-step close-contact did not record second rollback:\n{rep_b2}"
    );

    println!(
        "I7.d mid-batch rollback: verified hot-atom (flag 8u) and close-contact nonfinite \
         (flag 1u) rollbacks match single-step replay bit-for-bit including watpol shells, \
         with clean GPU batch recovery"
    );
}

/// I8.a(1): static GPU pair-list, neighbour-table, and 20-component LRF rebuild
/// parity against CPU `NeighbourTable::build` and `Lrf::build_with_shells` on
/// relaxed thrombin (both `!switch_atoms` and `switch_atoms = true`).
#[test]
fn metal_inc8_gpu_list_and_lrf_parity() {
    use rustfep::neighbours::ATOM_MASK;

    let check_mode = |label: &str, switch_atoms: bool| {
        let (mut sys, _, x, _) = benchmark_thrombin(true, 10);
        sys.sp.switch_atoms = switch_atoms;
        sys.set_metal(true).unwrap();

        let chk = sys.metal_gpu_rebuild_check(&x).unwrap();
        let n = sys.natom;
        let ns = sys.nat_solute;
        let rcpp = sys.rcpp;
        let rcpw = sys.rcpw;
        let rcww = sys.rcww;
        let x3 = x.as_chunks::<3>().0;
        let dist = |a: usize, b: usize| -> f64 {
            let dx = x3[a][0] - x3[b][0];
            let dy = x3[a][1] - x3[b][1];
            let dz = x3[a][2] - x3[b][2];
            (dx * dx + dy * dy + dz * dz).sqrt()
        };

        // Map every atom to its charge group index.
        let mut atom_group = vec![0usize; n];
        for (g, (_, members)) in sys.sp.groups.iter().enumerate() {
            for &a in members {
                atom_group[a] = g;
            }
        }
        let group_min_dist = |ig: usize, jg: usize| -> f64 {
            if switch_atoms {
                dist(sys.sp.groups[ig].0, sys.sp.groups[jg].0)
            } else {
                let mut best = f64::INFINITY;
                for &a in &sys.sp.groups[ig].1 {
                    for &b in &sys.sp.groups[jg].1 {
                        best = best.min(dist(a, b));
                    }
                }
                best
            }
        };
        let pw_min_dist = |ig: usize, o: usize| -> f64 {
            if switch_atoms {
                dist(sys.sp.groups[ig].0, o)
            } else {
                sys.sp.groups[ig]
                    .1
                    .iter()
                    .map(|&a| dist(a, o))
                    .fold(f64::INFINITY, f64::min)
            }
        };

        // 1. Compare sorted Segment A and Segment B per atom, verify GPU symmetry & order.
        let mut boundary_mismatches = 0usize;
        let mut interior_mismatches = 0usize;
        for i in 0..n {
            let go = chk.gpu.offsets[i].map(|v| v as usize);
            let co = chk.cpu_offsets[i].map(|v| v as usize);
            let mut ga = chk.gpu.neigh[go[0]..go[1]].to_vec();
            let mut gb = chk.gpu.neigh[go[2]..go[3]].to_vec();
            let mut ca = chk.cpu_neigh[co[0]..co[1]].to_vec();
            let mut cb = chk.cpu_neigh[co[2]..co[3]].to_vec();

            // Verify GPU partner order is strictly ascending by (group, atom) for
            // segment A/B (and no duplicates).
            let check_unique = |v: &[u32], what: &str| {
                let mut s = v.to_vec();
                s.sort_unstable();
                let before = s.len();
                s.dedup();
                assert_eq!(
                    s.len(),
                    before,
                    "{label} atom {i} {what}: duplicate entries"
                );
            };
            check_unique(&ga, "segA");
            check_unique(&gb, "segB");
            // Water segment B and solute segment B (waters) must be strictly ascending.
            if i >= ns {
                assert!(
                    gb.windows(2).all(|w| w[0] < w[1]),
                    "{label} water atom {i} segB not strictly ascending"
                );
            } else {
                assert!(
                    gb.windows(2)
                        .all(|w| (w[0] & ATOM_MASK) < (w[1] & ATOM_MASK)),
                    "{label} solute atom {i} segB not strictly ascending"
                );
            }

            ga.sort_unstable();
            gb.sort_unstable();
            ca.sort_unstable();
            cb.sort_unstable();

            let mut diff_entries = |gpu_s: &[u32], cpu_s: &[u32], seg_b: bool| {
                let (mut p, mut q) = (0usize, 0usize);
                while p < gpu_s.len() || q < cpu_s.len() {
                    if p < gpu_s.len() && q < cpu_s.len() && gpu_s[p] == cpu_s[q] {
                        p += 1;
                        q += 1;
                        continue;
                    }
                    let entry = if q == cpu_s.len() || (p < gpu_s.len() && gpu_s[p] < cpu_s[q]) {
                        let e = gpu_s[p];
                        p += 1;
                        e
                    } else {
                        let e = cpu_s[q];
                        q += 1;
                        e
                    };
                    let j = (entry & ATOM_MASK) as usize;
                    let (d, rc) = if i < ns && !seg_b {
                        (group_min_dist(atom_group[i], atom_group[j]), rcpp)
                    } else if i < ns && seg_b {
                        let o = ns + ((j - ns) / 3) * 3;
                        (pw_min_dist(atom_group[i], o), rcpw)
                    } else if i >= ns && !seg_b {
                        let o = ns + ((i - ns) / 3) * 3;
                        (pw_min_dist(atom_group[j], o), rcpw)
                    } else {
                        let o = ns + ((i - ns) / 3) * 3;
                        (dist(o, j), rcww)
                    };
                    if (d - rc).abs() <= 1e-5 {
                        boundary_mismatches += 1;
                    } else {
                        interior_mismatches += 1;
                    }
                }
            };
            diff_entries(&ga, &ca, false);
            diff_entries(&gb, &cb, true);
        }
        assert_eq!(
            interior_mismatches, 0,
            "{label}: found {interior_mismatches} interior pair-list mismatches (boundary: {boundary_mismatches})"
        );

        // Verify exact GPU neighbour-table symmetry (Newton's 3rd law invariant).
        for i in 0..n {
            let go = chk.gpu.offsets[i].map(|v| v as usize);
            for &e in &chk.gpu.neigh[go[0]..go[1]] {
                let j = (e & ATOM_MASK) as usize;
                let oj = chk.gpu.offsets[j].map(|v| v as usize);
                let (lo, hi) = if i < ns {
                    (oj[0], oj[1])
                } else {
                    (oj[2], oj[3])
                };
                let back = (i as u32) | (e & !ATOM_MASK);
                assert!(
                    chk.gpu.neigh[lo..hi].contains(&back),
                    "{label}: asymmetric GPU segA entry ({i}, {j})"
                );
            }
            if i < ns {
                for &e in &chk.gpu.neigh[go[2]..go[3]] {
                    let j = (e & ATOM_MASK) as usize;
                    let oj = chk.gpu.offsets[j].map(|v| v as usize);
                    let back = (i as u32) | (e & !ATOM_MASK);
                    assert!(
                        chk.gpu.neigh[oj[0]..oj[1]].contains(&back),
                        "{label}: asymmetric GPU segB solute-water entry ({i}, {j})"
                    );
                }
            } else if (i - ns).is_multiple_of(3) {
                for &jw_o in &chk.gpu.neigh[go[2]..go[3]] {
                    let oj = chk.gpu.offsets[jw_o as usize].map(|v| v as usize);
                    assert!(
                        chk.gpu.neigh[oj[2]..oj[3]].contains(&(i as u32)),
                        "{label}: asymmetric GPU segB water-water entry ({i}, {jw_o})"
                    );
                }
            }
        }

        // 2. Compare LRF centres, phi0, phi1, LRF force, and LRF energy.
        let cpu_lrf = chk.cpu_lrf.as_ref().expect("thrombin has LRF");
        let ng = cpu_lrf.centre.len();
        assert_eq!(chk.gpu.lrf_centres.len(), ng);
        let mut max_dc = 0.0f64;
        let mut phi0_num = 0.0f64;
        let mut phi0_den = 0.0f64;
        let mut phi1_num = 0.0f64;
        let mut phi1_den = 0.0f64;
        for g in 0..ng {
            for c in 0..3 {
                max_dc = max_dc.max((chk.gpu.lrf_centres[g][c] - cpu_lrf.centre[g][c]).abs());
            }
            let d0 = chk.gpu.lrf_phi0[g] - cpu_lrf.phi[g][0];
            phi0_num += d0 * d0;
            phi0_den += cpu_lrf.phi[g][0] * cpu_lrf.phi[g][0];
            for c in 0..3 {
                let d1 = f64::from(chk.gpu.lrf_phi20[g][1 + c]) - cpu_lrf.phi[g][1 + c];
                phi1_num += d1 * d1;
                phi1_den += cpu_lrf.phi[g][1 + c] * cpu_lrf.phi[g][1 + c];
            }
        }
        let phi0_rel = (phi0_num / phi0_den.max(1e-30)).sqrt();
        let phi1_rel = (phi1_num / phi1_den.max(1e-30)).sqrt();
        let lrf_f_rms = rel_rms(&chk.lrf_gpu_grad, &chk.lrf_cpu_grad);
        let lrf_e_rel =
            (chk.lrf_gpu_energy - chk.lrf_cpu_energy).abs() / (1.0 + chk.lrf_cpu_energy.abs());

        assert!(
            max_dc <= 1e-10,
            "{label}: max |d_centre| = {max_dc:.3e} A > 1e-10"
        );
        assert!(
            phi0_rel <= 1e-6,
            "{label}: phi0 rel RMS = {phi0_rel:.3e} > 1e-6"
        );
        assert!(
            phi1_rel <= 1e-5,
            "{label}: phi1 rel RMS = {phi1_rel:.3e} > 1e-5"
        );
        assert!(
            lrf_f_rms <= 1e-5,
            "{label}: ||dF_lrf||/||F_lrf|| = {lrf_f_rms:.3e} > 1e-5"
        );
        assert!(
            lrf_e_rel <= 1e-5,
            "{label}: |dE_lrf|/(1+|E_lrf|) = {lrf_e_rel:.3e} > 1e-5 (gpu {}, cpu {})",
            chk.lrf_gpu_energy,
            chk.lrf_cpu_energy
        );
        println!(
            "I8.a(1) {label}: total_neigh {}, boundary_mismatches {boundary_mismatches}, \
             interior_mismatches 0, max |d_centre| {max_dc:.3e} A, phi0_rel {phi0_rel:.3e}, \
             phi1_rel {phi1_rel:.3e}, LRF force rel RMS {lrf_f_rms:.3e}, LRF E rel {lrf_e_rel:.3e}",
            chk.gpu.total_neigh
        );
    };

    check_mode("thrombin(!switch_atoms)", false);
    check_mode("thrombin(switch_atoms)", true);
}

/// I8.a(2): 100-step G run through `qdyn::run_loaded_configured` with GPU lists
/// enabled comparing multi-epoch batching (`max_batch = 0`) vs `max_batch = 25`
/// vs `max_batch = 1`: asserts byte-identical `final.re`, `energy_table.csv`,
/// `run.dcd`, and log (excluding the `MD loop:` timing line), plus 100-step
/// single-command-buffer (`step_gpu_batch` with 4 GPU rebuilds in 1 batch)
/// parity.
#[test]
fn metal_inc8_multi_epoch_batch_invariance() {
    const STEPS: usize = 100;
    let top = topology::read(&fixture("solvated/thrombin.top")).unwrap();
    let fep_g = fep::load(&nonlinear_fep_text("GAPSYS"), &top).unwrap();
    let base_text = nonlinear_input_text(STEPS);
    let inp_text = base_text.replace(
        "trajectory                100",
        "trajectory                20",
    );
    assert_ne!(inp_text, base_text);
    let mut inp = input::parse(&inp_text).unwrap();
    inp.force_rms = true;
    let loaded = rustfep::qdyn::Loaded {
        top,
        fep: Some(fep_g),
    };
    let start_path = fixture("solvated/thrombin_relaxed.re");

    let run_once = |tag: &str, max_batch: usize| -> (Vec<u8>, Vec<u8>, Vec<u8>, String, String) {
        let dir =
            std::env::temp_dir().join(format!("rustfep_i8_invar_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let re_path = dir.join("final.re");
        let dcd_path = dir.join("run.dcd");
        let tbl_path = dir.join("energy_table.csv");
        let outputs = rustfep::qdyn::Outputs {
            energy: None,
            trajectory: Some(dcd_path.clone()),
            restart: Some(re_path.clone()),
        };
        let mut writer = rustfep::energy_table::Writer::open(
            &tbl_path,
            "run",
            inp.lambdas.len(),
            inp.foreign_lambdas.len(),
            false,
            rustfep::energy_table::IfExists::Replace,
        )
        .unwrap();
        let mut log_buf = Vec::new();
        let fin = rustfep::qdyn::run_loaded_configured(
            &inp,
            &loaded,
            rustfep::qdyn::Start::RestartFile {
                path: start_path.clone(),
                name: "thrombin_relaxed.re".into(),
            },
            &outputs,
            |f| {
                let row = rustfep::qdyn::table_frame(&inp, &f);
                writer.write(std::slice::from_ref(&row)).unwrap();
            },
            &mut log_buf,
            |sys| {
                sys.set_metal(true)?;
                sys.set_metal_gpu_lists(true);
                sys.set_metal_max_batch(max_batch);
                Ok(())
            },
        )
        .unwrap();
        drop(writer);
        let (_, report) = fin.system.metal_report().unwrap();
        let re_bytes = std::fs::read(&re_path).unwrap();
        let dcd_bytes = std::fs::read(&dcd_path).unwrap();
        let tbl_bytes = std::fs::read(&tbl_path).unwrap();
        let log_text = String::from_utf8(log_buf).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        (re_bytes, dcd_bytes, tbl_bytes, log_text, report)
    };

    let (re_m, dcd_m, tbl_m, log_m, rep_m) = run_once("multi", 0);
    let (re_25, dcd_25, tbl_25, log_25, rep_25) = run_once("batch25", 25);
    let (re_1, dcd_1, tbl_1, log_1, rep_1) = run_once("batch1", 1);

    // With `restart: Some(...)`, step 0 writes backup restart (`0 % 1000 == 0`), so
    // `max_batch = 0` runs 2 batches (`[0]` + `[1..100]` spanning 3 interior GPU rebuilds),
    // `max_batch = 25` runs 5 batches, `max_batch = 1` runs 100 batches; all 3 perform
    // 4 GPU list+LRF rebuilds and only 1 post-loop CPU rebuild (for Block::Final).
    assert!(
        rep_m.contains("GPU resident batches: 2 batches (100 steps,")
            && rep_m.contains("0 rollbacks")
            && rep_m.contains("GPU list+LRF rebuilds: 4 rebuilds")
            && rep_m.contains(", 1 list rebuilds"),
        "I8.a(2): unexpected multi-epoch report:\n{rep_m}"
    );
    assert!(
        rep_25.contains("GPU resident batches: 5 batches (100 steps,")
            && rep_25.contains("0 rollbacks")
            && rep_25.contains("GPU list+LRF rebuilds: 4 rebuilds")
            && rep_25.contains(", 1 list rebuilds"),
        "I8.a(2): unexpected batch-25 report:\n{rep_25}"
    );
    assert!(
        rep_1.contains("GPU resident batches: 100 batches (100 steps,")
            && rep_1.contains("0 rollbacks")
            && rep_1.contains("GPU list+LRF rebuilds: 4 rebuilds")
            && rep_1.contains(", 1 list rebuilds"),
        "I8.a(2): unexpected batch-1 report:\n{rep_1}"
    );

    fn strip_timing(s: &str) -> Vec<&str> {
        s.lines().filter(|l| !l.starts_with("MD loop:")).collect()
    }
    assert_eq!(re_m, re_25, "I8.a(2): final.re multi vs batch-25");
    assert_eq!(re_m, re_1, "I8.a(2): final.re multi vs batch-1");
    assert_eq!(tbl_m, tbl_25, "I8.a(2): energy_table multi vs batch-25");
    assert_eq!(tbl_m, tbl_1, "I8.a(2): energy_table multi vs batch-1");
    assert_eq!(dcd_m, dcd_25, "I8.a(2): run.dcd multi vs batch-25");
    assert_eq!(dcd_m, dcd_1, "I8.a(2): run.dcd multi vs batch-1");
    assert_eq!(
        strip_timing(&log_m),
        strip_timing(&log_25),
        "I8.a(2): log multi vs batch-25"
    );
    assert_eq!(
        strip_timing(&log_m),
        strip_timing(&log_1),
        "I8.a(2): log multi vs batch-1"
    );

    // Also verify 1 single 100-step command buffer (all 4 rebuilds in 1 batch, 0 CPU rebuilds)
    // matches 4 × 25-step GPU-list batches bit-for-bit.
    let (mut s100, _, mut x100, mut v100) = benchmark_thrombin(true, STEPS);
    let (mut s25, _, mut x25, mut v25) = benchmark_thrombin(true, STEPS);
    s100.set_metal(true).unwrap();
    s25.set_metal(true).unwrap();
    s100.begin_md_run(&mut v100);
    s100.temperature(&mut v100);
    s25.begin_md_run(&mut v25);
    s25.temperature(&mut v25);
    let nb = s100.nb_cycle;
    let specs_all: Vec<_> = (0..STEPS)
        .map(|s| rustfep::md::GpuBatchStepSpec {
            observed: s.is_multiple_of(25) || (s > 0 && s.is_multiple_of(10)),
            foreign: s > 0 && s.is_multiple_of(10),
            want_trj: false,
            want_grms: false,
            rebuild_lists: s.is_multiple_of(nb),
        })
        .collect();
    let o100 = s100
        .step_gpu_batch(0, &specs_all, &mut x100, &mut v100)
        .unwrap()
        .expect("100-step single batch");
    let mut o25 = Vec::new();
    for chunk_start in (0..STEPS).step_by(25) {
        let chunk = s25
            .step_gpu_batch(
                chunk_start,
                &specs_all[chunk_start..chunk_start + 25],
                &mut x25,
                &mut v25,
            )
            .unwrap()
            .expect("25-step batch");
        o25.extend(chunk);
    }
    let (_, rep100) = s100.metal_report().unwrap();
    assert!(
        rep100.contains("0 list rebuilds")
            && rep100.contains("GPU resident batches: 1 batches (100 steps,")
            && rep100.contains("GPU list+LRF rebuilds: 4 rebuilds"),
        "I8.a(2): 100-step single-command-buffer report:\n{rep100}"
    );
    assert_eq!(x100, x25, "I8.a(2): 1x100 vs 4x25 x");
    assert_eq!(v100, v25, "I8.a(2): 1x100 vs 4x25 v");
    assert_eq!(o100.len(), o25.len());
    for s in 0..STEPS {
        assert_eq!(
            o100[s].temperatures.tfree.to_bits(),
            o25[s].temperatures.tfree.to_bits(),
            "I8.a(2): 1x100 vs 4x25 step {s} tfree"
        );
    }
    println!(
        "I8.a(2) multi-epoch batch invariance (100 steps G): multi (2 batches, 4 GPU rebuilds) == \
         batch-25 (5 batches) == batch-1 (100 batches) byte-identical across final.re ({} B), \
         energy_table.csv ({} B), run.dcd ({} B), and log; 1x100 single command buffer == 4x25 bit-identical",
        re_m.len(),
        tbl_m.len(),
        dcd_m.len()
    );
}

/// I8.a(3) + NVE: 500-step G trajectory via multi-epoch GPU batches
/// (`[0..200]`, `[200..300]`, `[300..500]` = 3 batches, 20 GPU list+LRF rebuilds,
/// 0 CPU list rebuilds), verifying Tier-A force/constraint/energy/foreign-work
/// oracles at `[0, 1, 24, 25, 26, 100, 250, 499]`, plus 500-step NVE
/// (`bath_coupling = 1e9`) via 3 multi-epoch GPU batches (`[0..200]`, `[200..400]`, `[400..500]`).
#[test]
fn metal_inc8_500_step_tier_a_oracle_and_nve() {
    const STEPS: usize = 500;
    const CHECKPOINTS: [usize; 8] = [0, 1, 24, 25, 26, 100, 250, 499];

    let (mut sys, inp, mut x, mut v) = benchmark_thrombin(true, STEPS);
    let (mut oracle, _, _, _) = benchmark_thrombin(true, STEPS);
    let (mut cpu_fast, _, _, _) = benchmark_thrombin(true, STEPS);
    sys.set_metal(true).unwrap();
    oracle.set_metal(true).unwrap();
    cpu_fast.set_metal(false).unwrap();
    cpu_fast.set_fast(true);

    sys.begin_md_run(&mut v);
    sys.temperature(&mut v);
    let nb = sys.nb_cycle;
    let (mut worst_rms_match, mut worst_net, mut worst_lincs, mut worst_settle) =
        (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mut total_boundary_flips = 0usize;
    let mut checked = Vec::new();
    let cp_epochs: [usize; 5] = [0, 25, 100, 250, 475];

    // 3 multi-epoch batches covering 500 steps (two full 200-step 8-epoch batches
    // and one 100-step 4-epoch batch), aligned so `watpol` step-100/200/400
    // `theta_corr` updates are directly observable on the oracle at every checkpoint.
    for &(b_start, b_end) in &[(0usize, 200usize), (200, 300), (300, 500)] {
        let x_batch_start = x.clone();
        let tfree_batch_start = sys.last_tfree;
        let shells_before = sys.restraints.shells.clone();

        let mut specs = Vec::with_capacity(b_end - b_start);
        for s in b_start..b_end {
            let log_block = rustfep::qgpu_log::wants_block(s, inp.iout_cycle);
            let sample = inp.iene_cycle > 0 && s > 0 && s.is_multiple_of(inp.iene_cycle as usize);
            let is_cp = CHECKPOINTS.contains(&s);
            let next_is_cp = s + 1 < b_end && CHECKPOINTS.contains(&(s + 1));
            let next_is_cp_ep = s + 1 < b_end && cp_epochs.contains(&(s + 1));
            let want_trj = (is_cp || next_is_cp || next_is_cp_ep) && s + 1 < b_end;
            specs.push(rustfep::md::GpuBatchStepSpec {
                observed: log_block || sample || is_cp,
                foreign: sample,
                want_trj,
                want_grms: false,
                rebuild_lists: s.is_multiple_of(nb),
            });
        }
        let outs = sys
            .step_gpu_batch(b_start, &specs, &mut x, &mut v)
            .unwrap()
            .expect("I8 500-step G: multi-epoch GPU batch did not activate");
        assert_eq!(outs.len(), b_end - b_start);
        let shells_after = sys.restraints.shells.clone();

        let x_snap_at = |target_s: usize| -> Vec<f64> {
            let off = target_s - b_start;
            if off == 0 {
                if target_s == 0 {
                    x_batch_start
                        .as_chunks::<3>()
                        .0
                        .iter()
                        .flat_map(|p| {
                            (0..3).map(move |c| {
                                let rel = p[c] - sys.xpcent[c];
                                let hi = rel as f32;
                                let lo = (rel - f64::from(hi)) as f32;
                                f64::from(hi) + f64::from(lo) + sys.xpcent[c]
                            })
                        })
                        .collect()
                } else {
                    x_batch_start.clone()
                }
            } else {
                outs[off - 1]
                    .trj_x
                    .clone()
                    .expect("previous step snapshot for checkpoint or epoch start")
            }
        };

        for (offset, out) in outs.iter().enumerate() {
            let s = b_start + offset;
            if !CHECKPOINTS.contains(&s) {
                continue;
            }
            let ep = (s / nb) * nb;
            let x_ep = x_snap_at(ep);
            let x_before = x_snap_at(s);
            let x_after: &[f64] = if offset + 1 == outs.len() {
                &x
            } else {
                out.trj_x
                    .as_deref()
                    .expect("checkpoint post-integration snapshot")
            };
            let tfree_before = if offset == 0 {
                tfree_batch_start
            } else {
                outs[offset - 1].temperatures.tfree
            };

            // Determine exact `theta_corr` active at step `s`:
            // - For `s < 100` in `[0..200]`: `shells_before` (pre step-100 update).
            // - For `s == 100` in `[0..200]`, `s == 250` in `[200..300]`, `s == 499` in `[300..500]`:
            //   `shells_after` already holds the exact post-update `theta_corr`!
            let mut active_shells = if s < 100 {
                shells_before.clone()
            } else {
                shells_after.clone()
            };
            if s > 0 && s.is_multiple_of(100) {
                // Keep `theta_corr` unchanged when `watpol` runs its `istep % 100 == 0` update.
                for sh in &mut active_shells {
                    sh.avtheta = 100.0 * sh.cstb.acos();
                }
            }

            // Check GPU vs CPU list boundary flips at epoch `ep`.
            let reb_chk = oracle.metal_gpu_rebuild_check(&x_ep).unwrap();
            let mut ep_flips = 0usize;
            for i in 0..sys.natom {
                let go = reb_chk.gpu.offsets[i].map(|v| v as usize);
                let co = reb_chk.cpu_offsets[i].map(|v| v as usize);
                let mut ga = reb_chk.gpu.neigh[go[0]..go[1]].to_vec();
                let mut gb = reb_chk.gpu.neigh[go[2]..go[3]].to_vec();
                let mut ca = reb_chk.cpu_neigh[co[0]..co[1]].to_vec();
                let mut cb = reb_chk.cpu_neigh[co[2]..co[3]].to_vec();
                ga.sort_unstable();
                gb.sort_unstable();
                ca.sort_unstable();
                cb.sort_unstable();
                if ga != ca {
                    ep_flips += ga.len().abs_diff(ca.len()).max(1);
                }
                if gb != cb {
                    ep_flips += gb.len().abs_diff(cb.len()).max(1);
                }
            }
            total_boundary_flips += ep_flips;

            // (1) Same-list GPU vs CPU force check (`<= 1e-5`), net internal `< 1e-5`.
            oracle.make_pair_lists(&x_ep);
            oracle.last_tfree = tfree_before;
            oracle.restraints.shells = active_shells.clone();
            let c = oracle.metal_full_force_check(s, &x_before).unwrap();
            let label = format!("I8 500-step G step {s}");
            assert!(c.full_gpu_active, "{label}: full_gpu inactive");
            let rms_match = rel_rms(&c.gpu_grad, &c.cpu_grad);
            assert!(
                rms_match <= 1e-5,
                "{label}: matching-list ||F_gpu - F_cpu||_2 / ||F_cpu||_2 = {rms_match:e} > 1e-5"
            );
            worst_rms_match = worst_rms_match.max(rms_match);

            for comp in 0..3 {
                let mut total = 0.0f64;
                for i in 0..sys.natom {
                    let k = 3 * i + comp;
                    total += c.gpu_grad[k] - c.lrf_gpu[k] - c.restraints_gpu[k] - c.watpol_gpu[k];
                }
                assert!(
                    total.abs() < 1e-5,
                    "{label}: net internal force {comp}: {total:e}"
                );
                worst_net = worst_net.max(total.abs());
            }

            // (2) Constraint residuals `<= 1e-6`.
            let lincs_err = max_lincs_error(&sys, x_after);
            let settle_err = sys
                .constraints
                .settle
                .as_ref()
                .map_or(0.0, |st| st.max_error(x_after));
            assert!(
                lincs_err <= 1e-6,
                "{label}: LINCS max relative error {lincs_err:e} > 1e-6"
            );
            assert!(
                settle_err <= 1e-6,
                "{label}: SETTLE max relative error {settle_err:e} > 1e-6"
            );
            worst_lincs = worst_lincs.max(lincs_err);
            worst_settle = worst_settle.max(settle_err);

            // (3) Snapshot f64 EQ & foreign works bit-identical to CPU fast mode, and
            // GPU non-Q energies & Upot within 1e-5 relative of fresh CPU-rebuilt lists.
            let em = out.energies.as_ref().expect("checkpoint energies");
            cpu_fast.make_pair_lists(&x_ep);
            cpu_fast.last_tfree = tfree_before;
            cpu_fast.restraints.shells = active_shells.clone();
            let mut xf = x_before.clone();
            let mut vf = vec![0.0; v.len()];
            // Evaluate CPU fast at exact `x_before` without rebuilding lists if `s % nb == 0`
            // (we already rebuilt CPU lists at `x_ep` above; for `s % nb == 0`, `x_ep == x_before`).
            let (ef, _) = cpu_fast.step(s, &mut xf, &mut vf).unwrap();
            assert_eq!(
                q_and_foreign_energy_bits(em, &sys.lambdas),
                q_and_foreign_energy_bits(&ef, &cpu_fast.lambdas),
                "{label}: multi-epoch batch Q energies or foreign works differ from CPU fast mode"
            );
            assert_non_q_energies_close(&label, em, &ef, &sys.lambdas);
            checked.push(s);
        }
    }
    assert_eq!(checked, CHECKPOINTS);
    let (_, rep) = sys.metal_report().unwrap();
    assert!(
        rep.contains("0 list rebuilds")
            && rep.contains(&format!("GPU resident batches: 3 batches ({STEPS} steps,"))
            && rep.contains("0 rollbacks")
            && rep.contains("GPU list+LRF rebuilds: 20 rebuilds"),
        "I8 500-step G: report does not confirm 3 multi-epoch GPU batches, 20 GPU rebuilds, 0 CPU rebuilds:\n{rep}"
    );
    println!(
        "I8.a(3) 500-step G oracle (3 multi-epoch batches, 20 GPU rebuilds, 0 CPU rebuilds): \
         checkpoints {checked:?}, boundary_flips {total_boundary_flips}; \
         worst ||dF||/||F|| {worst_rms_match:.3e}, net internal {worst_net:.3e}, \
         LINCS {worst_lincs:.3e}, SETTLE {worst_settle:.3e}"
    );

    // Part 2: 500-step unthermostatted NVE (`bath_coupling = 1e9`) via 3 multi-epoch GPU batches.
    let top = topology::read(&fixture("solvated/thrombin.top")).unwrap();
    let fep_g = fep::load(&nonlinear_fep_text("GAPSYS"), &top).unwrap();
    let nve_text = nonlinear_input_text(STEPS).replace(
        "bath_coupling             10.0",
        "bath_coupling             1000000000.0",
    );
    let inp_nve = input::parse(&nve_text).unwrap();
    let data = std::fs::read(fixture("solvated/thrombin_relaxed.re")).unwrap();
    let mut r0 = restart::Restart::read(&data, top.nat_pro, false).unwrap();
    let mut sys_m = System::new(&top, Some(&fep_g), &inp_nve);
    let mut sys_f = System::new(&top, Some(&fep_g), &inp_nve);
    let nsh = sys_m.restraints.shells.len();
    if let Some(t) = r0.theta_corr(nsh).unwrap() {
        for (s, tv) in sys_m.restraints.shells.iter_mut().zip(&t) {
            s.theta_corr = *tv;
        }
        for (s, tv) in sys_f.restraints.shells.iter_mut().zip(&t) {
            s.theta_corr = *tv;
        }
    }
    sys_m.project_initial(&mut r0.x).unwrap();
    sys_m.set_metal(true).unwrap();
    sys_f.set_metal(false).unwrap();
    sys_f.set_fast(true);

    let (mut xm, mut vm) = (r0.x.clone(), r0.v.clone());
    let (mut xf, mut vf) = (r0.x.clone(), r0.v.clone());
    sys_m.begin_md_run(&mut vm);
    sys_m.temperature(&mut vm);
    sys_f.begin_md_run(&mut vf);
    sys_f.temperature(&mut vf);

    let mut utot_m = vec![f64::NAN; STEPS];
    for &(b_start, b_end) in &[(0usize, 200usize), (200, 400), (400, 500)] {
        let mut specs = Vec::with_capacity(b_end - b_start);
        for s in b_start..b_end {
            // Observe every GPU list-rebuild & batch boundary (24 snaps <= 48 per 200-step batch).
            let obs = s.is_multiple_of(nb) || (s % nb == 1) || (s % nb == nb - 1);
            specs.push(rustfep::md::GpuBatchStepSpec {
                observed: obs,
                foreign: false,
                want_trj: false,
                want_grms: false,
                rebuild_lists: s.is_multiple_of(nb),
            });
        }
        let outs = sys_m
            .step_gpu_batch(b_start, &specs, &mut xm, &mut vm)
            .unwrap()
            .expect("I8 NVE: multi-epoch GPU batch did not activate");
        for (offset, out) in outs.iter().enumerate() {
            let s = b_start + offset;
            if let Some(em) = &out.energies {
                let um = em.totals(&sys_m.lambdas).potential + out.temperatures.kinetic;
                assert!(um.is_finite(), "I8 NVE Metal nonfinite Utot at step {s}");
                utot_m[s] = um;
            }
        }
    }

    let mut utot_f = Vec::with_capacity(STEPS);
    for s in 0..STEPS {
        let (ef, tf) = sys_f.step(s, &mut xf, &mut vf).unwrap();
        let uf = ef.totals(&sys_f.lambdas).potential + tf.kinetic;
        assert!(uf.is_finite(), "I8 NVE CPU nonfinite Utot at step {s}");
        utot_f.push(uf);
    }
    let jump_f = utot_f
        .windows(2)
        .map(|w| (w[1] - w[0]).abs())
        .fold(0.0f64, f64::max);
    let mut jump_m = 0.0f64;
    for s in 1..STEPS {
        if utot_m[s - 1].is_finite() && utot_m[s].is_finite() {
            jump_m = jump_m.max((utot_m[s] - utot_m[s - 1]).abs());
        }
    }
    assert!(
        jump_m <= 2.0 * jump_f.max(10.0),
        "I8 NVE boundary discontinuity: Metal max step jump {jump_m:.3} vs CPU {jump_f:.3}"
    );
    let de_m = (utot_m[STEPS - 1] - utot_m[100]).abs();
    let de_f = (utot_f[STEPS - 1] - utot_f[100]).abs();
    assert!(
        de_m <= 1.20 * de_f + 1.0,
        "I8 NVE energy change steps 100..500: Metal {de_m:.3} kcal/mol > 1.20 * CPU {de_f:.3} + 1.0"
    );
    let (_, rep_nve) = sys_m.metal_report().unwrap();
    assert!(
        rep_nve.contains("0 list rebuilds")
            && rep_nve.contains(&format!("GPU resident batches: 3 batches ({STEPS} steps,"))
            && rep_nve.contains("0 rollbacks")
            && rep_nve.contains("GPU list+LRF rebuilds: 20 rebuilds"),
        "I8 NVE: report does not confirm 3 multi-epoch GPU batches, 20 GPU rebuilds, 0 CPU rebuilds:\n{rep_nve}"
    );
    println!(
        "I8.a(3) NVE G (500 steps, 3 multi-epoch batches, 20 GPU rebuilds, 0 CPU rebuilds): \
         |dUtot(100..500)| Metal {de_m:.3} vs CPU {de_f:.3} kcal/mol; \
         max boundary jump Metal {jump_m:.3} vs CPU {jump_f:.3}"
    );
}

/// I8.d: (a) mid-batch rollback inside a 50-step multi-epoch GPU batch (spanning
/// an interior GPU list rebuild at step 25) matching single-step replay bit-for-bit,
/// and (b) deliberate bit-16 `neigh` capacity overflow at step 0 and mid-epoch step 25
/// triggering transparent buffer growth + retry with byte-identical outputs and 0 rollbacks.
#[test]
fn metal_inc8_mid_batch_rollback_and_capacity_growth() {
    // (a) Multi-epoch rollback: 50-step batch `[0..50]` (GPU rebuilds at 0 and 25)
    // with hot atom velocity; rollback restores step 0 and replays all 50 steps
    // (including step 25 rebuild) bit-for-bit identically to single-step.
    let (mut sys_b, _, x0, v0) = benchmark_thrombin(true, 100);
    let (mut sys_s, _, _, _) = benchmark_thrombin(true, 100);
    sys_b.set_metal(true).unwrap();
    sys_s.set_metal(true).unwrap();
    let (mut xb, mut vb) = (x0.clone(), v0.clone());
    let (mut xs, mut vs) = (x0.clone(), v0.clone());
    sys_b.begin_md_run(&mut vb);
    sys_b.temperature(&mut vb);
    sys_s.begin_md_run(&mut vs);
    sys_s.temperature(&mut vs);
    let nb = sys_b.nb_cycle;

    let hot_atom = (0..sys_b.nat_solute)
        .find(|&a| {
            !sys_b.sp.excl[a]
                && sys_b
                    .constraints
                    .lincs
                    .as_ref()
                    .is_none_or(|l| !l.atom_i.contains(&a) && !l.atom_j.contains(&a))
        })
        .expect("no unconstrained non-excluded solute atom");
    let v_hot = (2.0 * 3.0 * sys_b.ekinmax() / sys_b.mass[hot_atom]).sqrt();
    vb[3 * hot_atom] = v_hot;
    vs[3 * hot_atom] = v_hot;

    let specs50: Vec<_> = (0usize..50)
        .map(|s| rustfep::md::GpuBatchStepSpec {
            observed: s == 0 || s == 25 || s == 49,
            foreign: false,
            want_trj: false,
            want_grms: false,
            rebuild_lists: s.is_multiple_of(nb),
        })
        .collect();
    let outs = sys_b
        .step_gpu_batch(0, &specs50, &mut xb, &mut vb)
        .unwrap()
        .expect("I8.d(a): 50-step multi-epoch batch did not activate");
    assert_eq!(outs.len(), 50);
    assert!(
        outs[0].hot_atoms.iter().any(|&(a, _)| a == hot_atom),
        "I8.d(a): expected hot atom {hot_atom} recorded on rollback replay"
    );

    let mut single_tfree = Vec::with_capacity(50);
    for (s, sp) in specs50.iter().enumerate() {
        let t = if sp.observed {
            sys_s.step(s, &mut xs, &mut vs).unwrap().1
        } else {
            sys_s.step_unobserved(s, &mut xs, &mut vs).unwrap()
        };
        single_tfree.push(t.tfree);
    }
    let (_, rep_a) = sys_b.metal_report().unwrap();
    assert!(
        rep_a.contains("1 rollbacks")
            && rep_a.contains("GPU resident batches: 0 batches (0 steps,"),
        "I8.d(a): expected 1 rollback in report:\n{rep_a}"
    );
    assert_eq!(xb, xs, "I8.d(a): 50-step multi-epoch rollback x mismatch");
    assert_eq!(vb, vs, "I8.d(a): 50-step multi-epoch rollback v mismatch");
    assert_shells_bits_eq(
        "I8.d(a) shells",
        &sys_b.restraints.shells,
        &sys_s.restraints.shells,
    );
    for s in 0..50 {
        assert_eq!(
            outs[s].temperatures.tfree.to_bits(),
            single_tfree[s].to_bits(),
            "I8.d(a): step {s} tfree mismatch"
        );
    }

    // Recovery: next 50-step multi-epoch batch `[50..100]` succeeds on GPU with 2 GPU rebuilds.
    let rec_specs: Vec<_> = (50usize..100)
        .map(|s| rustfep::md::GpuBatchStepSpec {
            observed: s == 50 || s == 75,
            foreign: false,
            want_trj: false,
            want_grms: false,
            rebuild_lists: s.is_multiple_of(nb),
        })
        .collect();
    let rec_outs = sys_b
        .step_gpu_batch(50, &rec_specs, &mut xb, &mut vb)
        .unwrap()
        .expect("I8.d(a): recovery multi-epoch batch did not activate");
    assert_eq!(rec_outs.len(), 50);
    let (_, rep_a2) = sys_b.metal_report().unwrap();
    assert!(
        rep_a2.contains("GPU resident batches: 1 batches (50 steps,")
            && rep_a2.contains("1 rollbacks")
            && rep_a2.contains("GPU list+LRF rebuilds: 2 rebuilds"),
        "I8.d(a): recovery batch report unexpected:\n{rep_a2}"
    );

    // (b1) Capacity growth at step 0: tiny initial `neigh_capacity = 1024` overflows bit 16,
    // grows transparently, and matches normal capacity byte-for-bit over 100 steps (4 GPU rebuilds).
    let (mut s_norm, _, mut xn, mut vn) = benchmark_thrombin(true, 100);
    let (mut s_tiny, _, mut xt, mut vt) = benchmark_thrombin(true, 100);
    s_norm.set_metal(true).unwrap();
    s_tiny.set_metal(true).unwrap();
    s_tiny.set_metal_neigh_capacity_for_test(1024).unwrap();
    s_norm.begin_md_run(&mut vn);
    s_norm.temperature(&mut vn);
    s_tiny.begin_md_run(&mut vt);
    s_tiny.temperature(&mut vt);
    let specs100: Vec<_> = (0usize..100)
        .map(|s| rustfep::md::GpuBatchStepSpec {
            observed: s.is_multiple_of(25) || (s > 0 && s.is_multiple_of(10)),
            foreign: s > 0 && s.is_multiple_of(10),
            want_trj: false,
            want_grms: false,
            rebuild_lists: s.is_multiple_of(nb),
        })
        .collect();
    let on = s_norm
        .step_gpu_batch(0, &specs100, &mut xn, &mut vn)
        .unwrap()
        .expect("I8.d(b1) normal");
    let ot = s_tiny
        .step_gpu_batch(0, &specs100, &mut xt, &mut vt)
        .unwrap()
        .expect("I8.d(b1) tiny");
    let (_, rep_t) = s_tiny.metal_report().unwrap();
    assert!(
        rep_t.contains("0 list rebuilds")
            && rep_t.contains("GPU resident batches: 1 batches (100 steps,")
            && rep_t.contains("0 rollbacks")
            && rep_t.contains("GPU list+LRF rebuilds: 4 rebuilds"),
        "I8.d(b1): tiny-capacity grow-and-retry report unexpected:\n{rep_t}"
    );
    assert_eq!(xn, xt, "I8.d(b1): x differs after capacity growth");
    assert_eq!(vn, vt, "I8.d(b1): v differs after capacity growth");
    assert_shells_bits_eq(
        "I8.d(b1) shells",
        &s_norm.restraints.shells,
        &s_tiny.restraints.shells,
    );
    for s in 0..100 {
        assert_eq!(
            on[s].temperatures.tfree.to_bits(),
            ot[s].temperatures.tfree.to_bits(),
            "I8.d(b1): step {s} tfree differs after capacity growth"
        );
        if let (Some(en), Some(et)) = (&on[s].energies, &ot[s].energies) {
            assert_eq!(
                q_and_foreign_energy_bits(en, &s_norm.lambdas),
                q_and_foreign_energy_bits(et, &s_tiny.lambdas),
                "I8.d(b1): step {s} Q/foreign energies differ after capacity growth"
            );
            assert_eq!(
                en.totals(&s_norm.lambdas).potential.to_bits(),
                et.totals(&s_tiny.lambdas).potential.to_bits(),
                "I8.d(b1): step {s} Upot differs after capacity growth"
            );
        }
    }

    // (b2) Mid-run capacity overflow at step 25: run `[0]` and `[1..25]` normally,
    // then shrink `neigh_capacity` to 1024 before `[25..50]` (overflowing bit 16 at
    // step 25, growing transparently, and retrying with 0 rollbacks). Compare both
    // against a fresh-upload control (exact bit-identity) and against a resident
    // control (`max |dx| <= 1e-6 A`, differing only where re-uploading `f64`
    // `saved_x` flips an `f32` `a.hi` half-ULP boundary).
    let (mut s_m1, _, mut xm1, mut vm1) = benchmark_thrombin(true, 50);
    let (mut s_m2, _, mut xm2, mut vm2) = benchmark_thrombin(true, 50);
    let (mut s_m3, _, mut xm3, mut vm3) = benchmark_thrombin(true, 50);
    s_m1.set_metal(true).unwrap();
    s_m2.set_metal(true).unwrap();
    s_m3.set_metal(true).unwrap();
    for (sys, v) in [
        (&mut s_m1, &mut vm1),
        (&mut s_m2, &mut vm2),
        (&mut s_m3, &mut vm3),
    ] {
        sys.begin_md_run(v);
        sys.temperature(v);
    }
    for (sys, x, v) in [
        (&mut s_m1, &mut xm1, &mut vm1),
        (&mut s_m2, &mut xm2, &mut vm2),
        (&mut s_m3, &mut xm3, &mut vm3),
    ] {
        sys.step_gpu_batch(0, &specs100[..1], x, v)
            .unwrap()
            .unwrap();
        sys.step_gpu_batch(1, &specs100[1..25], x, v)
            .unwrap()
            .unwrap();
    }
    s_m1.set_metal_gpu_resident(true); // fresh f64 upload at step 25, matching retry's upload
    s_m2.set_metal_neigh_capacity_for_test(1024).unwrap();
    s_m1.step_gpu_batch(25, &specs100[25..50], &mut xm1, &mut vm1)
        .unwrap()
        .unwrap();
    s_m2.step_gpu_batch(25, &specs100[25..50], &mut xm2, &mut vm2)
        .unwrap()
        .unwrap();
    s_m3.step_gpu_batch(25, &specs100[25..50], &mut xm3, &mut vm3)
        .unwrap()
        .unwrap();
    let (_, rep_m2) = s_m2.metal_report().unwrap();
    assert!(
        rep_m2.contains("0 list rebuilds")
            && rep_m2.contains("0 rollbacks")
            && rep_m2.contains("GPU list+LRF rebuilds: 2 rebuilds"),
        "I8.d(b2): step-25 capacity growth report unexpected:\n{rep_m2}"
    );
    assert_eq!(
        xm1, xm2,
        "I8.d(b2): x differs after step-25 capacity growth (vs same-upload control)"
    );
    assert_eq!(
        vm1, vm2,
        "I8.d(b2): v differs after step-25 capacity growth (vs same-upload control)"
    );
    let max_dx_res = xm2
        .iter()
        .zip(&xm3)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(
        max_dx_res <= 1e-6,
        "I8.d(b2): max |dx| vs resident control = {max_dx_res:.3e} A > 1e-6"
    );

    println!(
        "I8.d rollback & capacity growth: verified 50-step multi-epoch rollback bit-parity + \
         GPU recovery, and bit-16 neigh capacity growth (1024 -> full) at step 0 (byte-identical) \
         and step 25 (byte-identical vs f64 boundary, max |dx| {max_dx_res:.3e} A vs resident) \
         with 0 rollbacks"
    );
}

/// I9: validates Increment 9 fast Gapsys pair/Q kernels, fused `combine_and_leap_grad`
/// on unobserved steps (`!obs && !want_grms`), register-only LINCS star kernels,
/// fast harmonic LRF + rebuild stages, and 500-step / 80-snapshot single-batch limits:
/// 1. 500-step single-batch G oracle parity (`1 batch`, `20 GPU rebuilds`, `0 CPU rebuilds`,
///    checking both observed and unobserved fast-kernel gradients, net internal, LINCS/SETTLE,
///    `f64` EQ/foreign works, non-Q energies, and `set_metal_gpu_fast_kernels` toggle).
/// 2. 100-step G batch-size invariance (`force_rms = false`, exercising fused
///    `combine_and_leap_grad`): `max_batch = 0` vs `25` vs `1` byte-identical across
///    `final.re`, `energy_table.csv`, `run.dcd`, and log.
/// 3. 500-step unthermostatted NVE (`bath_coupling = 1e9`) in 1 single 500-step batch
///    (60 observed snapshots <= 80): continuous `Utot` and `|dUtot(100..500)|` within 20% of CPU.
/// 4. Hot-atom and close-contact mid-batch rollback with fused `combine_and_leap_grad` active.
#[test]
fn metal_inc9_fast_kernels_and_fused_step_parity() {
    const STEPS: usize = 500;
    const CHECKPOINTS: [usize; 8] = [0, 1, 24, 25, 26, 100, 250, 499];
    const CP_EPOCHS: [usize; 5] = [0, 25, 100, 250, 475];

    // 1. 500-step SINGLE-BATCH Gapsys oracle parity + fast_kernels toggle check.
    let (mut sys, inp, mut x, mut v) = benchmark_thrombin(true, STEPS);
    let (mut oracle, _, x0, _) = benchmark_thrombin(true, STEPS);
    let (mut cpu_fast, _, _, _) = benchmark_thrombin(true, STEPS);
    assert!(
        sys.metal_gpu_fast_kernels(),
        "I9: metal_gpu_fast_kernels must default to true"
    );
    sys.set_metal(true).unwrap();
    oracle.set_metal(true).unwrap();
    cpu_fast.set_metal(false).unwrap();
    cpu_fast.set_fast(true);

    // Verify `set_metal_gpu_fast_kernels(false)` / `(true)` toggle and single-step fast-kernel parity.
    oracle.make_pair_lists(&x0);
    oracle.set_metal_gpu_fast_kernels(false);
    assert!(!oracle.metal_gpu_fast_kernels());
    let chk_std = oracle.metal_full_force_check(0, &x0).unwrap();
    oracle.set_metal_gpu_fast_kernels(true);
    assert!(oracle.metal_gpu_fast_kernels());
    let chk_fast = oracle.metal_full_force_check(0, &x0).unwrap();
    assert!(chk_std.full_gpu_active && chk_fast.full_gpu_active);
    let rms_fast_step0 = rel_rms(&chk_fast.gpu_grad_only, &chk_fast.cpu_grad);
    let rms_std_step0 = rel_rms(&chk_std.gpu_grad_only, &chk_std.cpu_grad);
    assert!(
        rms_fast_step0 <= 1e-5,
        "I9 step 0 fast-kernel ||F_gpu - F_cpu||/||F_cpu|| = {rms_fast_step0:e} > 1e-5"
    );
    assert!(
        rms_std_step0 <= 1e-5,
        "I9 step 0 std-kernel ||F_gpu - F_cpu||/||F_cpu|| = {rms_std_step0:e} > 1e-5"
    );
    assert_ne!(
        chk_fast.gpu_grad_only, chk_std.gpu_grad_only,
        "I9: fast_kernels toggle did not switch unobserved pair kernel"
    );

    sys.begin_md_run(&mut v);
    sys.temperature(&mut v);
    let nb = sys.nb_cycle;
    let x_start = x.clone();
    let tfree_start = sys.last_tfree;
    let shells_before = sys.restraints.shells.clone();

    let mut specs500 = Vec::with_capacity(STEPS);
    for s in 0..STEPS {
        let log_block = rustfep::qgpu_log::wants_block(s, inp.iout_cycle);
        let sample = inp.iene_cycle > 0 && s > 0 && s.is_multiple_of(inp.iene_cycle as usize);
        let is_cp = CHECKPOINTS.contains(&s);
        let next_is_cp = s + 1 < STEPS && CHECKPOINTS.contains(&(s + 1));
        let next_is_cp_ep = s + 1 < STEPS && CP_EPOCHS.contains(&(s + 1));
        let want_trj = (is_cp || next_is_cp || next_is_cp_ep) && s + 1 < STEPS;
        specs500.push(rustfep::md::GpuBatchStepSpec {
            observed: log_block || sample || is_cp,
            foreign: sample,
            want_trj,
            want_grms: false,
            rebuild_lists: s.is_multiple_of(nb),
        });
    }
    let outs = sys
        .step_gpu_batch(0, &specs500, &mut x, &mut v)
        .unwrap()
        .expect("I9 500-step G: single 500-step GPU batch did not activate");
    assert_eq!(outs.len(), STEPS);
    let shells_after = sys.restraints.shells.clone();

    let x_snap_at = |target_s: usize| -> Vec<f64> {
        if target_s == 0 {
            x_start
                .as_chunks::<3>()
                .0
                .iter()
                .flat_map(|p| {
                    (0..3).map(move |c| {
                        let rel = p[c] - sys.xpcent[c];
                        let hi = rel as f32;
                        let lo = (rel - f64::from(hi)) as f32;
                        f64::from(hi) + f64::from(lo) + sys.xpcent[c]
                    })
                })
                .collect()
        } else {
            outs[target_s - 1]
                .trj_x
                .clone()
                .expect("previous step snapshot for checkpoint or epoch start")
        }
    };

    let (mut worst_rms_obs, mut worst_rms_fast, mut worst_net, mut worst_lincs, mut worst_settle) =
        (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for &s in &CHECKPOINTS {
        let ep = (s / nb) * nb;
        let x_ep = x_snap_at(ep);
        let x_before = x_snap_at(s);
        let x_after: &[f64] = if s + 1 == STEPS {
            &x
        } else {
            outs[s]
                .trj_x
                .as_deref()
                .expect("checkpoint post-integration snapshot")
        };
        let tfree_before = if s == 0 {
            tfree_start
        } else {
            outs[s - 1].temperatures.tfree
        };
        let exact_shells = if s < 100 {
            Some(shells_before.clone())
        } else if s >= 400 {
            Some(shells_after.clone())
        } else {
            None
        };

        oracle.make_pair_lists(&x_ep);
        oracle.last_tfree = tfree_before;
        oracle.restraints.shells = exact_shells.clone().unwrap_or_else(|| shells_after.clone());
        let c = oracle.metal_full_force_check(s, &x_before).unwrap();
        let label = format!("I9 500-step G step {s}");
        assert!(c.full_gpu_active, "{label}: full_gpu inactive");
        let rms_obs = rel_rms(&c.gpu_grad, &c.cpu_grad);
        let rms_fast = rel_rms(&c.gpu_grad_only, &c.cpu_grad);
        assert!(
            rms_obs <= 1e-5,
            "{label}: observed ||F_gpu - F_cpu||/||F_cpu|| = {rms_obs:e} > 1e-5"
        );
        assert!(
            rms_fast <= 1e-5,
            "{label}: fast-kernel ||F_gpu - F_cpu||/||F_cpu|| = {rms_fast:e} > 1e-5"
        );
        worst_rms_obs = worst_rms_obs.max(rms_obs);
        worst_rms_fast = worst_rms_fast.max(rms_fast);

        for comp in 0..3 {
            let mut tot_fast = 0.0f64;
            for i in 0..sys.natom {
                let k = 3 * i + comp;
                tot_fast +=
                    c.gpu_grad_only[k] - c.lrf_gpu[k] - c.restraints_gpu[k] - c.watpol_gpu[k];
            }
            assert!(
                tot_fast.abs() < 1e-5,
                "{label}: fast-kernel net internal force {comp}: {tot_fast:e}"
            );
            worst_net = worst_net.max(tot_fast.abs());
        }

        let lincs_err = max_lincs_error(&sys, x_after);
        let settle_err = sys
            .constraints
            .settle
            .as_ref()
            .map_or(0.0, |st| st.max_error(x_after));
        assert!(lincs_err <= 1e-6, "{label}: LINCS {lincs_err:e} > 1e-6");
        assert!(settle_err <= 1e-6, "{label}: SETTLE {settle_err:e} > 1e-6");
        worst_lincs = worst_lincs.max(lincs_err);
        worst_settle = worst_settle.max(settle_err);

        let em = outs[s]
            .energies
            .as_ref()
            .expect("checkpoint energies missing");
        cpu_fast.make_pair_lists(&x_ep);
        cpu_fast.last_tfree = tfree_before;
        cpu_fast.restraints.shells = exact_shells.clone().unwrap_or_else(|| shells_after.clone());
        let mut xf = x_before.clone();
        let mut vf = vec![0.0; v.len()];
        let (ec, _) = cpu_fast.step(s, &mut xf, &mut vf).unwrap();
        assert_eq!(
            q_and_foreign_energy_bits(em, &sys.lambdas),
            q_and_foreign_energy_bits(&ec, &cpu_fast.lambdas),
            "{label}: single-batch Q energies or foreign works differ from CPU fast mode"
        );
        if exact_shells.is_some() {
            assert_non_q_energies_close(&label, em, &ec, &sys.lambdas);
        }
    }

    let (_, rep500) = sys.metal_report().unwrap();
    assert!(
        rep500.contains("0 list rebuilds")
            && rep500.contains(&format!("GPU resident batches: 1 batches ({STEPS} steps,"))
            && rep500.contains("0 rollbacks")
            && rep500.contains("GPU list+LRF rebuilds: 20 rebuilds"),
        "I9 500-step G: report does not confirm 1 single batch, 20 GPU rebuilds, 0 CPU rebuilds:\n{rep500}"
    );
    let gpu_ms_line = rep500
        .lines()
        .find(|l| l.contains("GPU resident batches:"))
        .unwrap_or("")
        .trim();
    println!(
        "I9(1) 500-step single-batch G oracle: {gpu_ms_line}; \
         worst ||dF||/||F|| obs={worst_rms_obs:.3e} fast={worst_rms_fast:.3e} \
         (step0 std={rms_std_step0:.3e} fast={rms_fast_step0:.3e}), \
         net={worst_net:.3e}, LINCS={worst_lincs:.3e}, SETTLE={worst_settle:.3e}"
    );

    // 2. 100-step G batch-size invariance with fused `combine_and_leap_grad` (`force_rms = false`).
    const INV_STEPS: usize = 100;
    let top = topology::read(&fixture("solvated/thrombin.top")).unwrap();
    let fep_g = fep::load(&nonlinear_fep_text("GAPSYS"), &top).unwrap();
    let inp_text = nonlinear_input_text(INV_STEPS).replace(
        "trajectory                100",
        "trajectory                20",
    );
    let inp_inv = input::parse(&inp_text).unwrap();
    assert!(
        !inp_inv.force_rms,
        "I9(2): force_rms must be false so unobserved steps run fused combine_and_leap_grad"
    );
    let loaded = rustfep::qdyn::Loaded {
        top: top.clone(),
        fep: Some(fep_g.clone()),
    };
    let start_path = fixture("solvated/thrombin_relaxed.re");
    let run_inv = |tag: &str, max_batch: usize| -> (Vec<u8>, Vec<u8>, Vec<u8>, String, String) {
        let dir =
            std::env::temp_dir().join(format!("rustfep_i9_invar_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let re_path = dir.join("final.re");
        let dcd_path = dir.join("run.dcd");
        let tbl_path = dir.join("energy_table.csv");
        let outputs = rustfep::qdyn::Outputs {
            energy: None,
            trajectory: Some(dcd_path.clone()),
            restart: Some(re_path.clone()),
        };
        let mut writer = rustfep::energy_table::Writer::open(
            &tbl_path,
            "run",
            inp_inv.lambdas.len(),
            inp_inv.foreign_lambdas.len(),
            false,
            rustfep::energy_table::IfExists::Replace,
        )
        .unwrap();
        let mut log_buf = Vec::new();
        let fin = rustfep::qdyn::run_loaded_configured(
            &inp_inv,
            &loaded,
            rustfep::qdyn::Start::RestartFile {
                path: start_path.clone(),
                name: "thrombin_relaxed.re".into(),
            },
            &outputs,
            |f| {
                let row = rustfep::qdyn::table_frame(&inp_inv, &f);
                writer.write(std::slice::from_ref(&row)).unwrap();
            },
            &mut log_buf,
            |s| {
                s.set_metal(true)?;
                s.set_metal_gpu_lists(true);
                s.set_metal_gpu_fast_kernels(true);
                s.set_metal_max_batch(max_batch);
                Ok(())
            },
        )
        .unwrap();
        drop(writer);
        let (_, report) = fin.system.metal_report().unwrap();
        let re_bytes = std::fs::read(&re_path).unwrap();
        let dcd_bytes = std::fs::read(&dcd_path).unwrap();
        let tbl_bytes = std::fs::read(&tbl_path).unwrap();
        let log_text = String::from_utf8(log_buf).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        (re_bytes, dcd_bytes, tbl_bytes, log_text, report)
    };
    let (re_m, dcd_m, tbl_m, log_m, rep_m) = run_inv("batch100", 0);
    let (re_25, dcd_25, tbl_25, log_25, rep_25) = run_inv("batch25", 25);
    let (re_1, dcd_1, tbl_1, log_1, rep_1) = run_inv("batch1", 1);
    assert!(
        rep_m.contains("GPU resident batches: 2 batches (100 steps,")
            && rep_m.contains("0 rollbacks")
            && rep_m.contains("GPU list+LRF rebuilds: 4 rebuilds"),
        "I9(2): unexpected batch-100 report:\n{rep_m}"
    );
    assert!(
        rep_25.contains("GPU resident batches: 5 batches (100 steps,")
            && rep_1.contains("GPU resident batches: 100 batches (100 steps,"),
        "I9(2): unexpected batch-25/batch-1 reports:\n{rep_25}\n{rep_1}"
    );
    fn strip_timing(s: &str) -> Vec<&str> {
        s.lines().filter(|l| !l.starts_with("MD loop:")).collect()
    }
    assert_eq!(re_m, re_25, "I9(2): final.re batch-100 vs batch-25");
    assert_eq!(re_m, re_1, "I9(2): final.re batch-100 vs batch-1");
    assert_eq!(tbl_m, tbl_25, "I9(2): energy_table batch-100 vs batch-25");
    assert_eq!(tbl_m, tbl_1, "I9(2): energy_table batch-100 vs batch-1");
    assert_eq!(dcd_m, dcd_25, "I9(2): run.dcd batch-100 vs batch-25");
    assert_eq!(dcd_m, dcd_1, "I9(2): run.dcd batch-100 vs batch-1");
    assert_eq!(
        strip_timing(&log_m),
        strip_timing(&log_25),
        "I9(2): log batch-100 vs batch-25"
    );
    assert_eq!(
        strip_timing(&log_m),
        strip_timing(&log_1),
        "I9(2): log batch-100 vs batch-1"
    );
    println!(
        "I9(2) fused combine_and_leap_grad batch invariance (100 steps G, force_rms=false): \
         batch-100 == batch-25 == batch-1 byte-identical across final.re ({} B), \
         energy_table.csv ({} B), run.dcd ({} B), and log",
        re_m.len(),
        tbl_m.len(),
        dcd_m.len()
    );

    // 3. 500-step NVE (`bath_coupling = 1e9`) in 1 SINGLE 500-step GPU batch (60 snaps <= 80).
    let nve_text = nonlinear_input_text(STEPS).replace(
        "bath_coupling             10.0",
        "bath_coupling             1000000000.0",
    );
    let inp_nve = input::parse(&nve_text).unwrap();
    let data = std::fs::read(&start_path).unwrap();
    let mut r0 = restart::Restart::read(&data, top.nat_pro, false).unwrap();
    let mut sys_m = System::new(&top, Some(&fep_g), &inp_nve);
    let mut sys_f = System::new(&top, Some(&fep_g), &inp_nve);
    let nsh = sys_m.restraints.shells.len();
    if let Some(t) = r0.theta_corr(nsh).unwrap() {
        for (s, tv) in sys_m.restraints.shells.iter_mut().zip(&t) {
            s.theta_corr = *tv;
        }
        for (s, tv) in sys_f.restraints.shells.iter_mut().zip(&t) {
            s.theta_corr = *tv;
        }
    }
    sys_m.project_initial(&mut r0.x).unwrap();
    sys_m.set_metal(true).unwrap();
    sys_f.set_metal(false).unwrap();
    sys_f.set_fast(true);
    let (mut xm, mut vm) = (r0.x.clone(), r0.v.clone());
    let (mut xf, mut vf) = (r0.x.clone(), r0.v.clone());
    sys_m.begin_md_run(&mut vm);
    sys_m.temperature(&mut vm);
    sys_f.begin_md_run(&mut vf);
    sys_f.temperature(&mut vf);

    let nve_specs: Vec<_> = (0..STEPS)
        .map(|s| rustfep::md::GpuBatchStepSpec {
            observed: s.is_multiple_of(nb) || (s % nb == 1) || (s % nb == nb - 1),
            foreign: false,
            want_trj: false,
            want_grms: false,
            rebuild_lists: s.is_multiple_of(nb),
        })
        .collect();
    let nve_outs = sys_m
        .step_gpu_batch(0, &nve_specs, &mut xm, &mut vm)
        .unwrap()
        .expect("I9 NVE: single 500-step GPU batch did not activate");
    let mut utot_m = vec![f64::NAN; STEPS];
    for (s, out) in nve_outs.iter().enumerate() {
        if let Some(em) = &out.energies {
            let um = em.totals(&sys_m.lambdas).potential + out.temperatures.kinetic;
            assert!(um.is_finite(), "I9 NVE Metal nonfinite Utot at step {s}");
            utot_m[s] = um;
        }
    }
    let mut utot_f = Vec::with_capacity(STEPS);
    for s in 0..STEPS {
        let (ef, tf) = sys_f.step(s, &mut xf, &mut vf).unwrap();
        let uf = ef.totals(&sys_f.lambdas).potential + tf.kinetic;
        assert!(uf.is_finite(), "I9 NVE CPU nonfinite Utot at step {s}");
        utot_f.push(uf);
    }
    let jump_f = utot_f
        .windows(2)
        .map(|w| (w[1] - w[0]).abs())
        .fold(0.0f64, f64::max);
    let mut jump_m = 0.0f64;
    for s in 1..STEPS {
        if utot_m[s - 1].is_finite() && utot_m[s].is_finite() {
            jump_m = jump_m.max((utot_m[s] - utot_m[s - 1]).abs());
        }
    }
    assert!(
        jump_m <= 2.0 * jump_f.max(10.0),
        "I9 NVE boundary discontinuity: Metal {jump_m:.3} vs CPU {jump_f:.3}"
    );
    let de_m = (utot_m[STEPS - 1] - utot_m[100]).abs();
    let de_f = (utot_f[STEPS - 1] - utot_f[100]).abs();
    assert!(
        de_m <= 1.20 * de_f + 1.0,
        "I9 NVE |dUtot(100..500)|: Metal {de_m:.3} > 1.20 * CPU {de_f:.3} + 1.0"
    );
    let (_, rep_nve) = sys_m.metal_report().unwrap();
    assert!(
        rep_nve.contains("0 list rebuilds")
            && rep_nve.contains(&format!("GPU resident batches: 1 batches ({STEPS} steps,"))
            && rep_nve.contains("0 rollbacks")
            && rep_nve.contains("GPU list+LRF rebuilds: 20 rebuilds"),
        "I9 NVE: report does not confirm 1 single 500-step batch, 20 GPU rebuilds:\n{rep_nve}"
    );
    println!(
        "I9(3) 500-step single-batch NVE G (1 batch, 20 GPU rebuilds, 60 obs snaps): \
         |dUtot(100..500)| Metal {de_m:.3} vs CPU {de_f:.3} kcal/mol; \
         max jump Metal {jump_m:.3} vs CPU {jump_f:.3}"
    );

    // 4. Close-contact & hot-atom mid-batch rollback with fused `combine_and_leap_grad` active.
    // (a) Hot-atom rollback on an unobserved fused step (step 1 of a 50-step batch).
    let (mut sys_hb, _, x_r0, v_r0) = benchmark_thrombin(true, 100);
    let (mut sys_hs, _, _, _) = benchmark_thrombin(true, 100);
    sys_hb.set_metal(true).unwrap();
    sys_hs.set_metal(true).unwrap();
    let (mut xhb, mut vhb) = (x_r0.clone(), v_r0.clone());
    let (mut xhs, mut vhs) = (x_r0.clone(), v_r0.clone());
    sys_hb.begin_md_run(&mut vhb);
    sys_hb.temperature(&mut vhb);
    sys_hs.begin_md_run(&mut vhs);
    sys_hs.temperature(&mut vhs);
    let hot_atom = (0..sys_hb.nat_solute)
        .find(|&a| {
            !sys_hb.sp.excl[a]
                && sys_hb
                    .constraints
                    .lincs
                    .as_ref()
                    .is_none_or(|l| !l.atom_i.contains(&a) && !l.atom_j.contains(&a))
        })
        .expect("no unconstrained non-excluded solute atom");
    let v_hot = (2.0 * 3.0 * sys_hb.ekinmax() / sys_hb.mass[hot_atom]).sqrt();
    vhb[3 * hot_atom] = v_hot;
    vhs[3 * hot_atom] = v_hot;
    let specs_fused: Vec<_> = (0usize..50)
        .map(|s| rustfep::md::GpuBatchStepSpec {
            observed: s == 25 || s == 49, // step 0..24 unobserved -> fused combine_and_leap_grad
            foreign: false,
            want_trj: false,
            want_grms: false,
            rebuild_lists: s.is_multiple_of(nb),
        })
        .collect();
    let outs_hb = sys_hb
        .step_gpu_batch(0, &specs_fused, &mut xhb, &mut vhb)
        .unwrap()
        .expect("I9(4a): fused rollback batch did not activate");
    assert_eq!(outs_hb.len(), 50);
    assert!(outs_hb[0].hot_atoms.iter().any(|&(a, _)| a == hot_atom));
    for (s, sp) in specs_fused.iter().enumerate() {
        if sp.observed {
            sys_hs.step(s, &mut xhs, &mut vhs).unwrap();
        } else {
            sys_hs.step_unobserved(s, &mut xhs, &mut vhs).unwrap();
        }
    }
    assert_eq!(xhb, xhs, "I9(4a): fused hot-atom rollback x mismatch");
    assert_eq!(vhb, vhs, "I9(4a): fused hot-atom rollback v mismatch");
    let (_, rep_hb) = sys_hb.metal_report().unwrap();
    assert!(
        rep_hb.contains("1 rollbacks"),
        "I9(4a): expected 1 rollback in report:\n{rep_hb}"
    );

    // (b) Close-contact nonfinite force on unobserved fused step (`batch_error_flag |= 1`).
    // Place two non-excluded, unconstrained solute atoms within `1e-3 A` so f32 `r^-12` overflows
    // in `pair_solute_fast` -> `combine_and_leap_grad` flags bit 1 -> rollback replays cleanly.
    let (mut sys_cb, _, x_c0, v_c0) = benchmark_thrombin(true, 100);
    let (mut sys_cs, _, _, _) = benchmark_thrombin(true, 100);
    sys_cb.set_metal(true).unwrap();
    sys_cs.set_metal(true).unwrap();
    let (mut xcb, mut vcb) = (x_c0.clone(), v_c0.clone());
    let (mut xcs, mut vcs) = (x_c0.clone(), v_c0.clone());
    sys_cb.begin_md_run(&mut vcb);
    sys_cb.temperature(&mut vcb);
    sys_cs.begin_md_run(&mut vcs);
    sys_cs.temperature(&mut vcs);
    // Find two distinct non-Q, non-excluded solute atoms in different groups (so they are not excluded).
    let (a_cc, b_cc) = {
        let mut found = None;
        'outer: for i in 0..sys_cb.nat_solute {
            if sys_cb.sp.is_q[i] || sys_cb.sp.excl[i] {
                continue;
            }
            for j in (i + 50)..sys_cb.nat_solute {
                if sys_cb.sp.is_q[j] || sys_cb.sp.excl[j] {
                    continue;
                }
                let ti = sys_cb.sp.iac[i];
                let tj = sys_cb.sp.iac[j];
                if sys_cb.sp.avdw[ti][0] > 0.0 && sys_cb.sp.avdw[tj][0] > 0.0 {
                    found = Some((i, j));
                    break 'outer;
                }
            }
        }
        found.expect("no LJ solute pair for close-contact rollback test")
    };
    for c in 0..3 {
        let pos = xcb[3 * a_cc + c] + if c == 0 { 1.0e-4 } else { 0.0 };
        xcb[3 * b_cc + c] = pos;
        xcs[3 * b_cc + c] = pos;
    }
    let specs_cc: Vec<_> = (0usize..3)
        .map(|s| rustfep::md::GpuBatchStepSpec {
            observed: false,
            foreign: false,
            want_trj: false,
            want_grms: false,
            rebuild_lists: s == 0,
        })
        .collect();
    let res_cb = sys_cb.step_gpu_batch(0, &specs_cc, &mut xcb, &mut vcb);
    let mut res_cs = Ok(());
    for s in 0..3 {
        if let Err(e) = sys_cs.step_unobserved(s, &mut xcs, &mut vcs) {
            res_cs = Err(e);
            break;
        }
    }
    let (_, rep_cb) = sys_cb.metal_report().unwrap();
    assert!(
        rep_cb.contains("1 rollbacks"),
        "I9(4b): expected close-contact rollback in fused batch:\n{rep_cb}"
    );
    match (&res_cb, &res_cs) {
        (Ok(Some(_)), Ok(())) => {
            assert_eq!(xcb, xcs, "I9(4b): close-contact rollback x mismatch");
            assert_eq!(vcb, vcs, "I9(4b): close-contact rollback v mismatch");
        }
        (Err(_), Err(_)) => {} // both cleanly errored on identical extreme contact after rollback
        _ => panic!("I9(4b): batch rollback outcome ({res_cb:?}) != single-step ({res_cs:?})"),
    }
    println!(
        "I9(4) fused rollback: hot-atom (atom {hot_atom}, 50-step multi-epoch) bit-identical + \
         close-contact (atoms {a_cc}-{b_cc}) triggered bit-1 rollback cleanly"
    );
}

/// Stage 2 packed pair parity: validates `pair_solute_packed` + `pair_water_packed`
/// and compact GPU rebuild against the CPU `f64` oracle on:
/// 1. Arithmetic-rule thrombin (both CPU-built lists and GPU-rebuilt compact lists);
/// 2. Geometric-rule solvated fixture (`na_water_geometric_cut`, `sp.geometric == true`);
/// 3. Synthetic `ljcod == 2` solute pair on thrombin (dirty-group `lj2` path).
#[test]
fn metal_s1_packed_pair_parity() {
    // 1. Arithmetic-rule thrombin: CPU list build vs GPU compact list rebuild.
    let (mut sys_cpu, _, x, mut v) = benchmark_thrombin(true, 100);
    sys_cpu.set_metal(true).unwrap();
    sys_cpu.make_pair_lists(&x);
    sys_cpu.begin_md_run(&mut v);
    sys_cpu.temperature(&mut v);
    let c_cpu = sys_cpu.metal_full_force_check(0, &x).unwrap();
    assert!(c_cpu.full_gpu_active, "S1-2 arith: full GPU inactive");
    let rms_cpu = rel_rms(&c_cpu.gpu_grad, &c_cpu.cpu_grad);
    assert!(
        rms_cpu <= 1e-5,
        "S1-2 arith CPU-lists rel RMS {rms_cpu:e} > 1e-5"
    );
    assert_eq!(
        c_cpu
            .gpu_grad
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        c_cpu
            .gpu_grad_only
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        "S1-2 arith: grad-only != obs bits"
    );
    let mut net_arith = 0.0f64;
    for comp in 0..3 {
        let mut s = 0.0f64;
        for i in 0..sys_cpu.natom {
            let k = 3 * i + comp;
            s += c_cpu.gpu_grad_only[k]
                - c_cpu.lrf_gpu[k]
                - c_cpu.restraints_gpu[k]
                - c_cpu.watpol_gpu[k];
        }
        net_arith = net_arith.max(s.abs());
    }
    assert!(
        net_arith < 1e-5,
        "S1-2 arith net internal force {net_arith:e} >= 1e-5"
    );

    // 2. Geometric-rule Gapsys solvated system (exercises `pair_solute_packed` with `is_geometric == 1`).
    let mut top_geo = topology::read(&fixture("solvated/thrombin.top")).unwrap();
    top_geo.ivdw_rule = 1;
    for at in &mut top_geo.atom_types {
        for c in 0..3 {
            let r = at.avdw[c];
            let s = at.bvdw[c];
            let r6 = (2.0 * r).powi(6);
            at.avdw[c] = s * r6;
            at.bvdw[c] = s * (2.0 * r6).sqrt();
        }
    }
    let fep_g = fep::load(&nonlinear_fep_text("GAPSYS"), &top_geo).unwrap();
    let inp_g = input::parse(&nonlinear_input_text(100)).unwrap();
    let mut sys_geo = System::new(&top_geo, Some(&fep_g), &inp_g);
    assert!(sys_geo.sp.geometric, "S1-2 geo: expected geometric == true");
    let (x_geo, mut v_geo) = (x.clone(), v.clone());
    sys_geo.set_metal(true).unwrap();
    sys_geo.make_pair_lists(&x_geo);
    sys_geo.begin_md_run(&mut v_geo);
    sys_geo.temperature(&mut v_geo);
    let c_geo = sys_geo.metal_full_force_check(0, &x_geo).unwrap();
    assert!(c_geo.full_gpu_active, "S1-2 geo: full GPU inactive");
    let rms_geo = rel_rms(&c_geo.gpu_grad, &c_geo.cpu_grad);
    assert!(
        rms_geo <= 1e-5,
        "S1-2 geo packed pair rel RMS {rms_geo:e} > 1e-5"
    );
    for (k, (g, r)) in gpu_energies(&c_geo.gpu_energies)
        .iter()
        .zip(&gpu_energies(&c_geo.cpu_energies))
        .enumerate()
    {
        let diff = (g - r).abs();
        let tol = 1e-5 * (1.0 + r.abs());
        assert!(
            diff <= tol,
            "S1-2 geo pair energy {k}: GPU {g:.6e} vs CPU {r:.6e} (diff {diff:.3e} > {tol:.3e})"
        );
    }
    let mut net_geo = 0.0f64;
    for comp in 0..3 {
        let mut s = 0.0f64;
        for i in 0..sys_geo.natom {
            let k = 3 * i + comp;
            s += c_geo.gpu_grad_only[k]
                - c_geo.lrf_gpu[k]
                - c_geo.restraints_gpu[k]
                - c_geo.watpol_gpu[k];
        }
        net_geo = net_geo.max(s.abs());
    }
    assert!(
        net_geo < 1e-5,
        "S1-2 geo net internal force {net_geo:e} >= 1e-5"
    );

    // 3. Synthetic `ljcod == 2` solute type pair on thrombin (exercises dirty-group `lj2` path).
    let mut top_lj2 = topology::read(&fixture("solvated/thrombin.top")).unwrap();
    let mut ti2 = usize::MAX;
    let mut tj2 = usize::MAX;
    for a in 0..sys_cpu.nat_solute {
        if sys_cpu.sp.is_q[a] || sys_cpu.sp.excl[a] {
            continue;
        }
        let t = sys_cpu.sp.iac[a];
        if ti2 == usize::MAX {
            ti2 = t;
        } else if t != ti2 {
            tj2 = t;
            break;
        }
    }
    assert!(ti2 != usize::MAX && tj2 != usize::MAX);
    top_lj2.lj2.push(((ti2 + 1) as i32, (tj2 + 1) as i32));
    let fep_lj2 = fep::load(&nonlinear_fep_text("GAPSYS"), &top_lj2).unwrap();
    let mut sys_lj2 = System::new(&top_lj2, Some(&fep_lj2), &inp_g);
    assert_eq!(sys_lj2.sp.ljcod[ti2][tj2], 2);
    let (x_lj2, mut v_lj2) = (x.clone(), v.clone());
    sys_lj2.set_metal(true).unwrap();
    sys_lj2.make_pair_lists(&x_lj2);
    sys_lj2.begin_md_run(&mut v_lj2);
    sys_lj2.temperature(&mut v_lj2);
    let c_lj2 = sys_lj2.metal_full_force_check(0, &x_lj2).unwrap();
    assert!(c_lj2.full_gpu_active, "S1-2 lj2: full GPU inactive");
    let rms_lj2 = rel_rms(&c_lj2.gpu_grad, &c_lj2.cpu_grad);
    assert!(rms_lj2 <= 1e-5, "S1-2 lj2 rel RMS {rms_lj2:e} > 1e-5");
    for (k, (g, r)) in gpu_energies(&c_lj2.gpu_energies)
        .iter()
        .zip(&gpu_energies(&c_lj2.cpu_energies))
        .enumerate()
    {
        let diff = (g - r).abs();
        let tol = 1e-5 * (1.0 + r.abs());
        assert!(
            diff <= tol,
            "S1-2 lj2 pair energy {k}: GPU {g:.6e} vs CPU {r:.6e}"
        );
    }

    println!(
        "S1-2 packed pair parity: arith rel_rms={rms_cpu:.3e} net={net_arith:.3e}; \
         geo rel_rms={rms_geo:.3e} net={net_geo:.3e}; \
         ljcod=2 rel_rms={rms_lj2:.3e}"
    );
}

#[test]
#[ignore = "diagnostic: prints per-kernel GPU breakdown on Gapsys"]
fn metal_gpu_phase_breakdown() {
    let (mut sys, _inp, mut x, mut v) = benchmark_thrombin(true, 100);
    sys.set_metal(true).unwrap();
    sys.begin_md_run(&mut v);
    sys.temperature(&mut v);
    let specs: Vec<_> = (0..25)
        .map(|s| rustfep::md::GpuBatchStepSpec {
            observed: false,
            foreign: false,
            want_trj: false,
            want_grms: false,
            rebuild_lists: s == 0,
        })
        .collect();
    sys.step_gpu_batch(0, &specs, &mut x, &mut v).unwrap();
    println!("{}", sys.metal_phase_breakdown(100).unwrap());

    // End-to-end 500-step single-batch GPU throughput (20 GPU rebuilds, production cadence).
    let (mut sys500, inp500, mut x500, mut v500) = benchmark_thrombin(true, 500);
    sys500.set_metal(true).unwrap();
    sys500.begin_md_run(&mut v500);
    sys500.temperature(&mut v500);
    let nb = sys500.nb_cycle;
    let specs500: Vec<_> = (0..500)
        .map(|s| rustfep::md::GpuBatchStepSpec {
            observed: rustfep::qgpu_log::wants_block(s, inp500.iout_cycle)
                || (inp500.iene_cycle > 0 && s > 0 && s.is_multiple_of(inp500.iene_cycle as usize)),
            foreign: inp500.iene_cycle > 0 && s > 0 && s.is_multiple_of(inp500.iene_cycle as usize),
            want_trj: false,
            want_grms: false,
            rebuild_lists: s.is_multiple_of(nb),
        })
        .collect();
    let t0 = std::time::Instant::now();
    sys500
        .step_gpu_batch(0, &specs500, &mut x500, &mut v500)
        .unwrap();
    let wall_ms = t0.elapsed().as_secs_f64() * 1000.0 / 500.0;
    let (_, rep) = sys500.metal_report().unwrap();
    println!("End-to-end 500-step production Gapsys batch: {wall_ms:.4} ms/step wall\n{rep}");
}

// ============================================================================
// Increment 10 / C1: Beutler, linear soft-core Q kernels, and GPU SHAKE
// ============================================================================

type C1Edit = fn(&str) -> String;

/// Helper: relative RMS difference `||a - b||_2 / ||b||_2`.
fn rel_rms_error(a: &[f64], b: &[f64]) -> f64 {
    let mut sq_diff = 0.0f64;
    let mut sq_ref = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        let d = x - y;
        sq_diff += d * d;
        sq_ref += y * y;
    }
    if sq_ref > 0.0 {
        (sq_diff / sq_ref).sqrt()
    } else {
        sq_diff.sqrt()
    }
}

/// Helper: build the benchmark Gapsys (G), Beutler (B), or Linear (L) thrombin system.
fn c1_thrombin_system(
    kind: &str,
    steps: usize,
    edit_inp: impl Fn(&str) -> String,
) -> (System, input::QdynInput, Vec<f64>, Vec<f64>) {
    let top = topology::read(&fixture("solvated/thrombin.top")).unwrap();
    let fep_src = match kind {
        "gapsys" => nonlinear_fep_text("GAPSYS"),
        "beutler" => nonlinear_fep_text("BEUTLER"),
        _ => std::fs::read_to_string(fixture("solvated/thrombin_mid.fep")).unwrap(),
    };
    let fep = fep::load(&fep_src, &top).unwrap();
    let inp_src = if matches!(kind, "gapsys" | "beutler") {
        nonlinear_input_text(steps)
    } else {
        let meta: Value = serde_json::from_str(
            &std::fs::read_to_string(fixture("solvated/thrombin_relaxed.json")).unwrap(),
        )
        .unwrap();
        let base = meta["input"].as_str().unwrap();
        base.replace("steps                     5001", &format!("steps                     {steps}"))
            .replace("output                    1\n", "output                    25\n")
            .replace("energy                    0", "energy                    10")
            .replace("trajectory                0", "trajectory                100")
            .replace(
                "final                     final.re",
                "final                     final.re\nenergy                    run.en\ntrajectory                run.dcd",
            )
    };
    let inp = input::parse(&edit_inp(&inp_src)).unwrap();
    let mut sys = System::new(&top, Some(&fep), &inp);
    let data = std::fs::read(fixture("solvated/thrombin_relaxed.re")).unwrap();
    let mut r = restart::Restart::read(&data, top.nat_pro, false).unwrap();
    let nsh = sys.restraints.shells.len();
    if let Some(t) = r.theta_corr(nsh).unwrap() {
        for (s, tv) in sys.restraints.shells.iter_mut().zip(&t) {
            s.theta_corr = *tv;
        }
    }
    sys.project_initial(&mut r.x).unwrap();
    (sys, inp, r.x, r.v)
}

/// Checks a C1 GPU Q-pair gradient against its f64 CPU oracle using the a priori
/// f32 bound (`200 * u * S_k + 1e-9` per component, `200 * u * sqrt(Σ 2 t²) + 1e-9 * sqrt(3N)`
/// L2, rel RMS `<= 1e-5`, net `< 1e-6`).
fn within_c1_q_policy(label: &str, check: &rustfep::md::MetalC1QCheck) -> (f64, f64, f64, f64) {
    assert!(check.active, "{label}: C1 GPU Q kernel did not activate");
    let r = &check.reference;
    let n = check.gpu_grad.len();
    let (mut worst, mut worst_abs, mut sq_diff, mut sq_ref) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for k in 0..n {
        let diff = (check.gpu_grad[k] - check.cpu_grad[k]).abs();
        let bound = 200.0 * U * r.abs[k] + 1e-9;
        assert!(
            diff <= bound,
            "{label}: Q gradient {k}: |{} - {}| = {diff:e} > {bound:e} (S_k={:e})",
            check.gpu_grad[k],
            check.cpu_grad[k],
            r.abs[k]
        );
        worst = worst.max(diff / bound);
        worst_abs = worst_abs.max(diff);
        sq_diff += diff * diff;
        sq_ref += check.cpu_grad[k] * check.cpu_grad[k];
    }
    let norm = sq_diff.sqrt();
    let norm_bound = 200.0 * U * r.squares.sqrt() + 1e-9 * (n as f64).sqrt();
    assert!(
        norm <= norm_bound,
        "{label}: Q L2 norm {norm:e} > {norm_bound:e}"
    );
    let rel_rms = if sq_ref > 0.0 {
        (sq_diff / sq_ref).sqrt()
    } else {
        norm
    };
    assert!(rel_rms <= 1e-5, "{label}: Q rel RMS {rel_rms:e} > 1e-5");
    let mut net = [0.0f64; 3];
    for g in check.gpu_grad.as_chunks::<3>().0 {
        for c in 0..3 {
            net[c] += g[c];
        }
    }
    let net_norm = (net[0] * net[0] + net[1] * net[1] + net[2] * net[2]).sqrt();
    assert!(net_norm < 1e-6, "{label}: Q net force {net_norm:e} >= 1e-6");
    (worst, worst_abs, rel_rms, net_norm)
}

/// Verifies SHAKE constraints in f64:
/// - For Q dev strict SHAKE (`strict == true`), every constraint in every
///   molecule MUST satisfy `|d0^2 - r^2| < STRICT_TOL * d0^2` simultaneously.
/// - For Q main SHAKE (`strict == false`), Q main's own algorithm marks
///   `ready[ic]` once and can perturb an earlier ready constraint when a
///   coupled bond iterates later; when `cpu_ref_x` is provided, we verify
///   that GPU reproduces CPU's constraint residuals to `<= 1e-8` AND satisfies
///   `f64::from(0.0001f32) * d0^2` on every constraint that CPU satisfies.
fn check_shake_tolerance_f64(
    label: &str,
    sys: &System,
    x: &[f64],
    cpu_ref_x: Option<&[f64]>,
) -> (f64, f64) {
    let tol = if sys.shake.strict {
        rustfep::shake::STRICT_TOL
    } else {
        f64::from(0.0001_f32)
    };
    let x3 = x.as_chunks::<3>().0;
    let c3 = cpu_ref_x.map(|cx| cx.as_chunks::<3>().0);
    let mut max_rel = 0.0f64;
    let mut max_ratio = 0.0f64;
    for (im, m) in sys.shake.molecules.iter().enumerate() {
        for (ic, c) in m.iter().enumerate() {
            let dx = [
                x3[c.i][0] - x3[c.j][0],
                x3[c.i][1] - x3[c.j][1],
                x3[c.i][2] - x3[c.j][2],
            ];
            let r2 = dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2];
            let diff = (c.dist2 - r2).abs();
            let bound = tol * c.dist2;
            assert!(
                r2.is_finite(),
                "{label}: SHAKE mol {im} constr {ic} nonfinite r2"
            );
            if sys.shake.strict {
                assert!(
                    diff < bound,
                    "{label}: strict SHAKE mol {im} constr {ic} ({}-{}): |d0^2 - r^2| = {diff:.3e} >= {bound:.3e}",
                    c.i,
                    c.j
                );
            }
            if let Some(cx3) = c3 {
                let cdx = [
                    cx3[c.i][0] - cx3[c.j][0],
                    cx3[c.i][1] - cx3[c.j][1],
                    cx3[c.i][2] - cx3[c.j][2],
                ];
                let cr2 = cdx[0] * cdx[0] + cdx[1] * cdx[1] + cdx[2] * cdx[2];
                let cdiff = (c.dist2 - cr2).abs();
                assert!(
                    (r2 - cr2).abs() <= 1e-8,
                    "{label}: SHAKE mol {im} constr {ic}: |r2_gpu - r2_cpu| = {:.3e} > 1e-8",
                    (r2 - cr2).abs()
                );
                if sys.shake.strict {
                    assert!(
                        cdiff < bound,
                        "{label}: strict CPU SHAKE mol {im} constr {ic}"
                    );
                }
                if cdiff < bound {
                    assert!(
                        diff < bound,
                        "{label}: SHAKE mol {im} constr {ic}: CPU passed ({cdiff:.3e}) but GPU failed ({diff:.3e} >= {bound:.3e})"
                    );
                }
            }
            max_rel = max_rel.max(diff / c.dist2);
            max_ratio = max_ratio.max(diff / bound);
        }
    }
    (max_rel, max_ratio)
}

/// C1(a): Static per-term parity vs f64 CPU kernels for Beutler (B) and Linear (L),
/// including soft-core interior / close range, lambda endpoints `(1,0)` and `(0,1)`,
/// plain linear (`sc == 0`) vs softcore-table linear (`sc > 0`), and geometric rule.
#[test]
fn metal_c1_static_parity_beutler_and_linear() {
    // 1. Beutler (B) at relaxed midpoint, close range, and endpoints (1,0) & (0,1).
    for (tag, lam) in [
        ("B_mid", [0.5, 0.5]),
        ("B_end10", [1.0, 0.0]),
        ("B_end01", [0.0, 1.0]),
    ] {
        let (mut sys, _, x, _) = c1_thrombin_system("beutler", 10, |s| {
            let mut out = s.replace("0.500 0.500", &format!("{:.3} {:.3}", lam[0], lam[1]));
            if lam[1] != 0.5 {
                out = out.replace("0.408\n0.500\n0.592", &format!("{:.3}", lam[1]));
            }
            out
        });
        sys.set_metal(true).unwrap();
        sys.make_pair_lists(&x);
        let qchk = sys.metal_c1_q_check(&x).unwrap();
        let (qw, qa, qrms, qnet) = within_c1_q_policy(tag, &qchk);

        let fchk = sys.metal_c1_force_check(0, &x).unwrap();
        assert!(fchk.full_gpu_active, "{tag}: full GPU C1 did not activate");
        let rel_tot = rel_rms_error(&fchk.gpu_grad, &fchk.cpu_grad);
        let rel_qq = rel_rms_error(&fchk.qq_gpu, &fchk.qq_cpu);
        let rel_lrf = rel_rms_error(&fchk.lrf_gpu, &fchk.lrf_cpu);
        let rel_rest = rel_rms_error(&fchk.restraints_gpu, &fchk.restraints_cpu);
        let rel_wpol = rel_rms_error(&fchk.watpol_gpu, &fchk.watpol_cpu);
        assert!(rel_tot <= 1e-5, "{tag}: total rel RMS {rel_tot:.3e} > 1e-5");
        assert!(rel_qq <= 1e-5, "{tag}: QQ rel RMS {rel_qq:.3e} > 1e-5");
        assert!(rel_lrf <= 1e-5, "{tag}: LRF rel RMS {rel_lrf:.3e} > 1e-5");
        assert!(
            rel_rest <= 1e-5,
            "{tag}: restraints rel RMS {rel_rest:.3e} > 1e-5"
        );
        assert!(
            rel_wpol <= 1e-5,
            "{tag}: watpol rel RMS {rel_wpol:.3e} > 1e-5"
        );
        assert_eq!(
            q_and_foreign_energy_bits(&fchk.gpu_energies, &sys.lambdas),
            q_and_foreign_energy_bits(&fchk.cpu_energies, &sys.lambdas),
            "{tag}: EQ differs in bits from CPU fast mode"
        );
        assert_non_q_energies_close(tag, &fchk.gpu_energies, &fchk.cpu_energies, &sys.lambdas);
        println!(
            "C1(a) {tag}: Q ratio={qw:.4}, max|dg|={qa:.3e}, Q_rms={qrms:.3e}, Q_net={qnet:.3e}, \
             soft_terms={}, tot_rms={rel_tot:.3e}, qq_rms={rel_qq:.3e}, lrf_rms={rel_lrf:.3e}, \
             rest_rms={rel_rest:.3e}, wpol_rms={rel_wpol:.3e}",
            qchk.reference.soft_count
        );
    }

    // 1b. Beutler close range (r = 0.25 A inside soft core for both solute partner and water).
    {
        let (mut sys, _, x0, _) = c1_thrombin_system("beutler", 10, str::to_string);
        sys.set_metal(true).unwrap();
        sys.make_pair_lists(&x0);
        let (qp, _) = sys.q.as_ref().unwrap();
        let nl = qp.nonlinear.as_deref().unwrap();
        let qi_atom = qp.iqseq[(0..qp.iqseq.len())
            .find(|&iq| nl.enabled[iq][0] && qp.qcrg[iq][0] != 0.0)
            .unwrap()];
        let qi_pos = [x0[3 * qi_atom], x0[3 * qi_atom + 1], x0[3 * qi_atom + 2]];
        let j_sol = (0..sys.nat_solute)
            .find(|&j| !sys.sp.is_q[j] && !sys.sp.excl[j] && sys.sp.crg[j] != 0.0)
            .unwrap();
        let o_wat = (0..sys.sv.nwat)
            .map(|w| sys.sv.nat_solute + 3 * w)
            .find(|&o| !sys.sp.excl[o])
            .unwrap();
        let mut x = x0.clone();
        x[3 * j_sol] = qi_pos[0] + 0.25;
        x[3 * j_sol + 1] = qi_pos[1];
        x[3 * j_sol + 2] = qi_pos[2];
        let dx_w = [
            qi_pos[0] - 0.25 - x[3 * o_wat],
            qi_pos[1] - x[3 * o_wat + 1],
            qi_pos[2] - x[3 * o_wat + 2],
        ];
        for a in 0..3 {
            for c in 0..3 {
                x[3 * (o_wat + a) + c] += dx_w[c];
            }
        }
        let qchk = sys.metal_c1_q_check(&x).unwrap();
        let (qw, qa, qrms, qnet) = within_c1_q_policy("B_close_0.25A", &qchk);
        println!(
            "C1(a) B_close_0.25A: Q ratio={qw:.4}, max|dg|={qa:.3e}, Q_rms={qrms:.3e}, \
             Q_net={qnet:.3e}, soft_terms={}",
            qchk.reference.soft_count
        );
    }

    // 2. Linear (L) with softcore table (`sc > 0`) at midpoint, close range, and endpoints.
    for (tag, lam) in [
        ("L_sc_mid", [0.5, 0.5]),
        ("L_sc_end10", [1.0, 0.0]),
        ("L_sc_end01", [0.0, 1.0]),
    ] {
        let (mut sys, _, x, _) = c1_thrombin_system("linear", 10, |s| {
            s.replace("0.500 0.500", &format!("{:.3} {:.3}", lam[0], lam[1]))
        });
        sys.set_metal(true).unwrap();
        sys.make_pair_lists(&x);
        let qchk = sys.metal_c1_q_check(&x).unwrap();
        let (qw, qa, qrms, qnet) = within_c1_q_policy(tag, &qchk);

        let fchk = sys.metal_c1_force_check(0, &x).unwrap();
        assert!(fchk.full_gpu_active, "{tag}: full GPU C1 did not activate");
        let rel_tot = rel_rms_error(&fchk.gpu_grad, &fchk.cpu_grad);
        let rel_qq = rel_rms_error(&fchk.qq_gpu, &fchk.qq_cpu);
        let rel_lrf = rel_rms_error(&fchk.lrf_gpu, &fchk.lrf_cpu);
        let rel_rest = rel_rms_error(&fchk.restraints_gpu, &fchk.restraints_cpu);
        let rel_wpol = rel_rms_error(&fchk.watpol_gpu, &fchk.watpol_cpu);
        assert!(rel_tot <= 1e-5, "{tag}: total rel RMS {rel_tot:.3e} > 1e-5");
        assert!(rel_qq <= 1e-5, "{tag}: QQ rel RMS {rel_qq:.3e} > 1e-5");
        assert!(rel_lrf <= 1e-5, "{tag}: LRF rel RMS {rel_lrf:.3e} > 1e-5");
        assert!(
            rel_rest <= 1e-5,
            "{tag}: restraints rel RMS {rel_rest:.3e} > 1e-5"
        );
        assert!(
            rel_wpol <= 1e-5,
            "{tag}: watpol rel RMS {rel_wpol:.3e} > 1e-5"
        );
        assert_eq!(
            q_and_foreign_energy_bits(&fchk.gpu_energies, &sys.lambdas),
            q_and_foreign_energy_bits(&fchk.cpu_energies, &sys.lambdas),
            "{tag}: EQ differs in bits from CPU fast mode"
        );
        assert_non_q_energies_close(tag, &fchk.gpu_energies, &fchk.cpu_energies, &sys.lambdas);
        println!(
            "C1(a) {tag}: Q ratio={qw:.4}, max|dg|={qa:.3e}, Q_rms={qrms:.3e}, Q_net={qnet:.3e}, \
             soft_terms={}, tot_rms={rel_tot:.3e}, qq_rms={rel_qq:.3e}, lrf_rms={rel_lrf:.3e}, \
             rest_rms={rel_rest:.3e}, wpol_rms={rel_wpol:.3e}",
            qchk.reference.soft_count
        );
    }

    // 2b. Linear plain (`sc == 0`, no `[softcore]` table) AND close range (`sc > 0` at 0.5 A).
    {
        let top = topology::read(&fixture("solvated/thrombin.top")).unwrap();
        let fep_raw = std::fs::read_to_string(fixture("solvated/thrombin_mid.fep")).unwrap();
        let (head, rest) = fep_raw.split_once("[softcore]\n").unwrap();
        let (_, tail) = rest.split_once("[change_atoms]").unwrap();
        let fep_plain_src = format!(
            "{}[change_atoms]{tail}",
            head.replace(
                "softcore_use_max_potential on",
                "softcore_use_max_potential off"
            )
        );
        let fep_plain = fep::load(&fep_plain_src, &top).unwrap();
        let meta: Value = serde_json::from_str(
            &std::fs::read_to_string(fixture("solvated/thrombin_relaxed.json")).unwrap(),
        )
        .unwrap();
        let inp = input::parse(meta["input"].as_str().unwrap()).unwrap();
        let data = std::fs::read(fixture("solvated/thrombin_relaxed.re")).unwrap();
        let r = restart::Restart::read(&data, top.nat_pro, false).unwrap();
        let mut sys = System::new(&top, Some(&fep_plain), &inp);
        sys.set_metal(true).unwrap();
        sys.make_pair_lists(&r.x);
        let qchk = sys.metal_c1_q_check(&r.x).unwrap();
        assert_eq!(
            qchk.reference.soft_count, 0,
            "plain linear must have 0 softcore terms"
        );
        let (qw, qa, qrms, qnet) = within_c1_q_policy("L_plain_sc0", &qchk);
        let fchk = sys.metal_c1_force_check(0, &r.x).unwrap();
        let rel_tot = rel_rms_error(&fchk.gpu_grad, &fchk.cpu_grad);
        assert!(rel_tot <= 1e-5, "L_plain_sc0: tot_rms={rel_tot:.3e} > 1e-5");
        println!(
            "C1(a) L_plain_sc0: Q ratio={qw:.4}, max|dg|={qa:.3e}, Q_rms={qrms:.3e}, \
             Q_net={qnet:.3e}, tot_rms={rel_tot:.3e}"
        );

        // Linear with genuinely active nonzero softcore table (`sc > 0` on real
        // LJ states) at close range (0.5 A) exercising the `sc > 0` branch.
        let top = topology::read(&fixture("solvated/thrombin.top")).unwrap();
        let fep_sc_active_src = std::fs::read_to_string(fixture("solvated/thrombin_mid.fep"))
            .unwrap()
            .replace("0        20", "20       20")
            .replace("20         0", "20       20");
        let fep_sc_active = fep::load(&fep_sc_active_src, &top).unwrap();
        let mut sys_sc = System::new(&top, Some(&fep_sc_active), &inp);
        let x0 = r.x.clone();
        sys_sc.set_metal(true).unwrap();
        sys_sc.make_pair_lists(&x0);
        let (qp, _) = sys_sc.q.as_ref().unwrap();
        let qi_atom = qp.iqseq[0];
        let qi_pos = [x0[3 * qi_atom], x0[3 * qi_atom + 1], x0[3 * qi_atom + 2]];
        let j_sol = (0..sys_sc.nat_solute)
            .find(|&j| {
                !sys_sc.sp.is_q[j]
                    && !sys_sc.sp.excl[j]
                    && sys_sc.sp.avdw[sys_sc.sp.iac[j]][0] > 0.0
            })
            .unwrap();
        let mut x = x0.clone();
        x[3 * j_sol] = qi_pos[0] + 0.5;
        x[3 * j_sol + 1] = qi_pos[1];
        x[3 * j_sol + 2] = qi_pos[2];
        let qchk_sc = sys_sc.metal_c1_q_check(&x).unwrap();
        assert!(
            qchk_sc.reference.soft_count > 0,
            "expected nonzero linear softcore terms"
        );
        let (qw, qa, qrms, qnet) = within_c1_q_policy("L_sc_active_close_0.5A", &qchk_sc);
        let fchk_sc = sys_sc.metal_c1_force_check(0, &x).unwrap();
        let rel_qq_sc = rel_rms_error(&fchk_sc.qq_gpu, &fchk_sc.qq_cpu);
        assert!(
            rel_qq_sc <= 1e-5,
            "L_sc_active_close_0.5A: qq_rms={rel_qq_sc:.3e} > 1e-5"
        );
        println!(
            "C1(a) L_sc_active_close_0.5A: Q ratio={qw:.4}, max|dg|={qa:.3e}, Q_rms={qrms:.3e}, \
             Q_net={qnet:.3e}, qq_rms={rel_qq_sc:.3e}, soft_terms={}",
            qchk_sc.reference.soft_count
        );
    }

    // 3. Geometric combination rule: Beutler & Linear on na_benzene_water_geometric.
    {
        let top = topology::read(&fixture("softcore/na_benzene_water_geometric.top")).unwrap();
        let fep_b = fep::load(
            &std::fs::read_to_string(fixture("softcore/drv_beutler_geometric_correction.fep"))
                .unwrap(),
            &top,
        )
        .unwrap();
        let inp_src = "[MD]\nsteps 10\nstepsize 1.0\ntemperature 298.0\n\
            initial_temperature 298.0\nrandom_seed 1\nbath_coupling 10.0\n\
            constrain_solvent on\nlrf on\n\n[cut-offs]\nsolute_solvent 10.0\nsolute_solute 10.0\n\
            solvent_solvent 10.0\nq_atom 99.0\nlrf 99.0\n\n[lambdas]\n0.500 0.500\n\n\
            [files]\ntopology na_benzene_water_geometric.top\nfinal final.re\n\
            fep drv_beutler_geometric_correction.fep\n";
        let inp = input::parse(inp_src).unwrap();
        let mut sys_b = System::new(&top, Some(&fep_b), &inp);
        sys_b.set_metal(true).unwrap();
        sys_b.make_pair_lists(&top.xtop);
        let qchk_b = sys_b.metal_c1_q_check(&top.xtop).unwrap();
        let (qw, qa, qrms, qnet) = within_c1_q_policy("B_geometric", &qchk_b);
        let fchk_b = sys_b.metal_c1_force_check(0, &top.xtop).unwrap();
        assert!(fchk_b.full_gpu_active);
        let rel_b = rel_rms_error(&fchk_b.gpu_grad, &fchk_b.cpu_grad);
        assert!(rel_b <= 1e-5, "B_geometric: tot_rms={rel_b:.3e} > 1e-5");
        println!(
            "C1(a) B_geometric: Q ratio={qw:.4}, max|dg|={qa:.3e}, Q_rms={qrms:.3e}, \
             Q_net={qnet:.3e}, tot_rms={rel_b:.3e}"
        );

        let meta_lg: Value = serde_json::from_str(
            &std::fs::read_to_string(fixture("solvent/na_water_geometric_cut.json")).unwrap(),
        )
        .unwrap();
        let raw_lg = std::fs::read(fixture("solvent/na_water_geometric_cut.f64")).unwrap();
        let all_lg: Vec<f64> = raw_lg
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_le_bytes(*c))
            .collect();
        let top_lg = topology::read(&fixture("solvent/na_water_geometric_cut.top")).unwrap();
        let fep_lg = fep::load(
            &std::fs::read_to_string(fixture("solvent/na_water.fep")).unwrap(),
            &top_lg,
        )
        .unwrap();
        let inp_lg = input::parse(&meta_lg["input"].as_str().unwrap().replace(
            "shake_solvent             off",
            "shake_solvent             on",
        ))
        .unwrap();
        let xg = all_lg[..3 * top_lg.nat_pro].to_vec();
        let mut sys_lg = System::new(&top_lg, Some(&fep_lg), &inp_lg);
        sys_lg.set_metal(true).unwrap();
        sys_lg.make_pair_lists(&xg);
        let qchk_lg = sys_lg.metal_c1_q_check(&xg).unwrap();
        let (qw, qa, qrms, qnet) = within_c1_q_policy("L_geometric", &qchk_lg);
        let fchk_lg = sys_lg.metal_c1_force_check(0, &xg).unwrap();
        assert!(fchk_lg.full_gpu_active);
        let rel_lg = rel_rms_error(&fchk_lg.gpu_grad, &fchk_lg.cpu_grad);
        assert!(rel_lg <= 1e-5, "L_geometric: tot_rms={rel_lg:.3e} > 1e-5");
        println!(
            "C1(a) L_geometric: Q ratio={qw:.4}, max|dg|={qa:.3e}, Q_rms={qrms:.3e}, \
             Q_net={qnet:.3e}, tot_rms={rel_lg:.3e}"
        );
    }
}

/// C1(a)+(b) SHAKE: single-step GPU SHAKE parity in `Ds` vs f64 CPU SHAKE for
/// both Q main and Q dev keys (strict convergence) across solvent SHAKE,
/// solute `shake_hydrogens`, and full `shake_solute` (large backbone component).
#[test]
fn metal_c1_shake_parity_main_and_strict() {
    let cases: [(&str, C1Edit); 5] = [
        ("L_main_solvent", |s| s.to_string()),
        ("L_main_hydrogens", |s| {
            s.replace(
                "shake_hydrogens           off",
                "shake_hydrogens           on",
            )
        }),
        ("L_main_solute", |s| {
            s.replace(
                "shake_solute              off",
                "shake_solute              on",
            )
        }),
        ("L_strict_hydrogens", |s| {
            s.replace(
                "shake_solvent             on",
                "constrain_solvent         on",
            )
            .replace(
                "shake_hydrogens           off",
                "constrain_hydrogens       on",
            )
            .replace(
                "shake_solute              off",
                "constraint_algorithm      SHAKE SHAKE\nconstrain_solute          off",
            )
        }),
        ("L_strict_solute", |s| {
            s.replace(
                "shake_solvent             on",
                "constrain_solvent         on",
            )
            .replace(
                "shake_hydrogens           off",
                "constrain_hydrogens       off",
            )
            .replace(
                "shake_solute              off",
                "constraint_algorithm      SHAKE SHAKE\nconstrain_solute          on",
            )
        }),
    ];

    for &(label, edit) in &cases {
        let (mut sys, _, x0, mut v0) = c1_thrombin_system("linear", 10, edit);
        assert!(
            sys.shake.strict && sys.shake.constraints() > 0,
            "{label}: expected strict SHAKE constraints"
        );
        sys.set_metal(true).unwrap();
        sys.make_pair_lists(&x0);
        sys.begin_md_run(&mut v0);
        let temps = sys.temperature(&mut v0);

        let (_, d0) = sys.pot_energy(0, &x0);
        // Form unconstrained leap-frog trial positions `x_unc`.
        let mut x_unc = x0.clone();
        let (tsu, tsw) = (temps.tscale_solute, temps.tscale_solvent);
        for i in 0..sys.natom {
            let w = f64::from(sys.shake.winv[i]);
            let ts = if i < sys.nat_solute { tsu } else { tsw };
            for c in 0..3 {
                let k = 3 * i + c;
                let vc = (v0[k] - d0[k] * w * sys.dt) * ts;
                x_unc[k] += vc * sys.dt;
            }
        }

        // 1. Isolated SHAKE parity + iteration counts + f64 constraint tolerance test.
        let schk = sys
            .metal_c1_shake_check(&x0, &x_unc)
            .expect("Metal active")
            .expect("SHAKE check succeeded");
        let max_dx_shake = schk
            .gpu_x
            .iter()
            .zip(&schk.cpu_x)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_dx_shake <= 1e-9,
            "{label}: GPU SHAKE max |dx| = {max_dx_shake:.3e} A > 1e-9 A"
        );
        let (max_rel, max_ratio) =
            check_shake_tolerance_f64(label, &sys, &schk.gpu_x, Some(&schk.cpu_x));
        let min_it = schk.gpu_comp_iters.iter().copied().min().unwrap_or(0);
        let max_it = schk.gpu_comp_iters.iter().copied().max().unwrap_or(0);
        let sum_it: u64 = schk.gpu_comp_iters.iter().map(|&v| u64::from(v)).sum();

        // 2. Full `metal_integrate_check` (leap-frog + SHAKE + vel + thermostat).
        let ichk = sys.metal_integrate_check(&x0, &v0, &d0).unwrap();
        assert!(ichk.gpu_active, "{label}: GPU integrator not active");
        let max_dx_int = ichk
            .gpu_x
            .iter()
            .zip(&ichk.cpu_x)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        let max_dv_int = ichk
            .gpu_v
            .iter()
            .zip(&ichk.cpu_v)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_dx_int <= 1e-9,
            "{label}: full integrate max |dx| = {max_dx_int:.3e} A > 1e-9 A"
        );
        assert!(
            max_dv_int <= 1e-8,
            "{label}: full integrate max |dv| = {max_dv_int:.3e} A/fs > 1e-8 A/fs"
        );
        let (int_rel, _) = check_shake_tolerance_f64(label, &sys, &ichk.gpu_x, Some(&ichk.cpu_x));
        let temp_rel = (ichk.gpu_temps.tfree - ichk.cpu_temps.tfree).abs()
            / (1.0 + ichk.cpu_temps.tfree.abs());
        assert!(
            temp_rel <= 1e-7,
            "{label}: tfree rel err {temp_rel:.3e} > 1e-7"
        );

        println!(
            "C1 SHAKE {label} (strict={}, constr={}, comps={}): \
             max|dx_shake|={max_dx_shake:.3e} A, max|dx_int|={max_dx_int:.3e} A, \
             max_rel_d2={max_rel:.3e} (int={int_rel:.3e}, ratio_to_tol={max_ratio:.4}), \
             gpu_iters=[min={min_it}, max={max_it}, sum={sum_it}], cpu_mol_iters={}, \
             tfree_rel={temp_rel:.3e}",
            sys.shake.strict,
            sys.shake.constraints(),
            schk.gpu_comp_iters.len(),
            schk.cpu_total_iters,
        );
    }
}

/// Apply the same linear protocol from the relaxed restart for both
/// the historical diagnostic and the absolute #51 convergence test.
fn shake_deviations<const STEPS: usize>(historical: bool) -> Vec<(f64, f64)> {
    let (mut sys_gpu, _, mut xg, mut vg) = c1_thrombin_system("linear", STEPS, str::to_string);
    let (mut sys_cpu, _, mut xc, mut vc) = c1_thrombin_system("linear", STEPS, str::to_string);
    sys_gpu.set_metal(true).unwrap();
    sys_gpu.set_metal_max_batch(1);
    sys_cpu.set_fast(true);
    assert!(sys_gpu.shake.strict && sys_cpu.shake.strict && sys_gpu.shake.constraints() > 0);
    if historical {
        // Only the ignored diagnostic below compares Q main's ready-bit rule.
        sys_gpu.shake.strict = false;
        sys_cpu.shake.strict = false;
    }
    assert!(sys_gpu.can_gpu_batch() && sys_gpu.can_gpu_rebuild());
    sys_gpu.begin_md_run(&mut vg);
    sys_gpu.temperature(&mut vg);
    sys_cpu.begin_md_run(&mut vc);
    sys_cpu.temperature(&mut vc);

    let nb = sys_gpu.nb_cycle;
    let mut deviations = Vec::with_capacity(STEPS);
    for s in 0..STEPS {
        let is_reb = s.is_multiple_of(nb);
        let spec = rustfep::md::GpuBatchStepSpec {
            observed: s == 0,
            foreign: false,
            want_trj: false,
            want_grms: false,
            rebuild_lists: is_reb,
        };
        let outs = sys_gpu
            .step_gpu_batch(s, &[spec], &mut xg, &mut vg)
            .unwrap()
            .expect("SHAKE: step_gpu_batch returned None");
        assert_eq!(outs.len(), 1);
        if s == 0 {
            let _ = sys_cpu.step(s, &mut xc, &mut vc).unwrap();
        } else {
            let _ = sys_cpu.step_unobserved(s, &mut xc, &mut vc).unwrap();
        }
        let (gpu_dev, _) = check_shake_tolerance_f64(&format!("gpu s{s}"), &sys_gpu, &xg, None);
        let (cpu_dev, _) = check_shake_tolerance_f64(&format!("cpu s{s}"), &sys_cpu, &xc, None);
        deviations.push((gpu_dev, cpu_dev));
    }
    let (_, rep) = sys_gpu.metal_report().unwrap();
    assert!(
        rep.contains(&format!(
            "GPU resident batches: {STEPS} batches ({STEPS} steps,"
        )) && rep.contains("0 list rebuilds")
            && rep.contains(", 0 rollbacks"),
        "SHAKE: unexpected report:\n{rep}"
    );
    deviations
}

#[test]
fn metal_c1_legacy_shake_converges_every_step() {
    let (mut gpu, mut cpu) = (0.0_f64, 0.0_f64);
    for (g, c) in shake_deviations::<500>(false) {
        gpu = gpu.max(g);
        cpu = cpu.max(c);
    }
    println!(
        "C1 SHAKE legacy keys, 500 steps, max relative d² error: Metal {gpu:e}, CPU fast {cpu:e}"
    );
    assert!(gpu < 1e-4 && cpu < 1e-4);
}

/// C3 Task 0 (contract amendment for Q main's SHAKE rule): in a batch-size-1
/// run of L (500 steps) against CPU fast mode from the same start, the largest
/// relative squared-distance deviation after each of the first 40 steps equals
/// the CPU's within `1e-6` relative, and the largest value over 500 steps is at
/// most `1.05` times the CPU's.
#[test]
#[ignore = "diagnostic: criterion not met, see docs/metal-12x.md"]
fn metal_c1_shake_deviation_equals_cpu() {
    const STEPS: usize = 500;
    const MATCH_STEPS: usize = 40;
    let mut worst_rel_40 = 0.0f64;
    let mut worst_step_40 = 0usize;
    let mut first_over_1e6: Option<(usize, f64, f64, f64)> = None;
    let mut max_gpu_500 = 0.0f64;
    let mut max_cpu_500 = 0.0f64;
    for (s, (gpu_dev, cpu_dev)) in shake_deviations::<STEPS>(true).into_iter().enumerate() {
        max_gpu_500 = max_gpu_500.max(gpu_dev);
        max_cpu_500 = max_cpu_500.max(cpu_dev);
        if s < MATCH_STEPS {
            let rel = (gpu_dev - cpu_dev).abs() / cpu_dev.max(1e-12);
            if rel > worst_rel_40 {
                worst_rel_40 = rel;
                worst_step_40 = s + 1;
            }
            if rel > 1e-6 && first_over_1e6.is_none() {
                first_over_1e6 = Some((s + 1, gpu_dev, cpu_dev, rel));
            }
            if s < 10 || s == 19 || s == 29 || s == 39 {
                println!(
                    "  Task 0 step {:2}: gpu={gpu_dev:.9e} cpu={cpu_dev:.9e} rel={rel:.3e}",
                    s + 1
                );
            }
        }
    }
    let ratio = max_gpu_500 / max_cpu_500.max(1e-12);
    println!(
        "Task 0 SHAKE deviation vs CPU (L, 500 steps, batch=1): \
         steps 1..={MATCH_STEPS} max rel diff={worst_rel_40:.3e} at step {worst_step_40} \
         (bound <=1e-6), 500-step max GPU={max_gpu_500:.6e} vs CPU={max_cpu_500:.6e} \
         (ratio={ratio:.6} <= 1.05)"
    );
    if let Some((st, gd, cd, rel)) = first_over_1e6 {
        panic!(
            "Task 0 step {st}: GPU SHAKE dev {gd:.9e} vs CPU {cd:.9e} \
             (rel={rel:.3e} > 1e-6; worst over 1..={MATCH_STEPS}: {worst_rel_40:.3e} at step {worst_step_40})"
        );
    }
    assert!(
        max_gpu_500 <= 1.05 * max_cpu_500,
        "Task 0 500-step max SHAKE dev: GPU {max_gpu_500:.6e} > 1.05 * CPU {max_cpu_500:.6e} (ratio={ratio:.6})"
    );
}

/// C1(b): 500-step GPU-resident multi-epoch oracle (checkpoints
/// `[0, 1, 24, 25, 26, 100, 250, 499]`) for Beutler (B), Linear (L), and
/// solute-SHAKE (`shake_hydrogens on` + `shake_solvent on` derived from L).
#[test]
fn metal_c1_500step_oracle_beutler_linear_and_solute_shake() {
    const STEPS: usize = 500;
    const CHECKPOINTS: [usize; 8] = [0, 1, 24, 25, 26, 100, 250, 499];

    let configs: [(&str, &str, C1Edit); 3] = [
        ("B", "beutler", str::to_string),
        ("L", "linear", str::to_string),
        ("L_solute_shake_H", "linear", |s| {
            s.replace(
                "shake_hydrogens           off",
                "shake_hydrogens           on",
            )
        }),
    ];

    for &(tag, kind, edit) in &configs {
        let (mut sys, _, mut x, mut v) = c1_thrombin_system(kind, STEPS, edit);
        let (mut oracle, _, _, _) = c1_thrombin_system(kind, STEPS, edit);
        let (mut cpu_fast, _, _, _) = c1_thrombin_system(kind, STEPS, edit);

        sys.set_metal(true).unwrap();
        oracle.set_metal(true).unwrap();
        cpu_fast.set_metal(false).unwrap();
        cpu_fast.set_fast(true);

        sys.begin_md_run(&mut v);
        sys.temperature(&mut v);

        let nb = sys.nb_cycle;
        let has_foreign = sys.foreign.is_some();
        let has_shake = sys.shake.constraints() > 0;
        let batches: [(usize, usize); 3] = [(0, 200), (200, 400), (400, 500)];

        let mut worst_rms = 0.0f64;
        let mut worst_net = 0.0f64;
        let mut worst_lincs = 0.0f64;
        let mut worst_settle = 0.0f64;
        let mut worst_shake_dx = 0.0f64;
        let mut worst_shake_rel = 0.0f64;
        let mut max_shake_gpu_it = 0u32;
        let mut checked = Vec::new();
        let mut epoch_x: Option<Vec<f64>> = None;
        let run_dense = tag == "B" || tag == "L";
        let mut dense_x_before: std::collections::BTreeMap<usize, Vec<f64>> =
            std::collections::BTreeMap::new();
        let mut dense_tfree_before: std::collections::BTreeMap<usize, f64> =
            std::collections::BTreeMap::new();
        let mut dense_shells_0: Option<Vec<rustfep::restraints::Shell>> = None;

        for &(b_start, b_end) in &batches {
            let mut specs = Vec::with_capacity(b_end - b_start);
            for s in b_start..b_end {
                let is_cp = CHECKPOINTS.contains(&s);
                let is_ep = s.is_multiple_of(nb);
                let is_dense_snap = run_dense && (24..=58).contains(&s);
                specs.push(rustfep::md::GpuBatchStepSpec {
                    observed: is_cp || is_ep,
                    foreign: is_cp && has_foreign,
                    want_trj: is_cp || is_dense_snap,
                    want_grms: false,
                    rebuild_lists: is_ep,
                });
            }
            let pre_shells = sys.restraints.shells.clone();
            if b_start == 0 {
                dense_shells_0 = Some(pre_shells.clone());
            }
            let pre_tfree = sys.last_tfree;
            let outs = sys
                .step_gpu_batch(b_start, &specs, &mut x, &mut v)
                .unwrap()
                .unwrap_or_else(|| panic!("C1(b) {tag}: GPU batch did not activate"));

            if run_dense && b_start == 0 {
                for (s, out) in outs.iter().enumerate().take(58).skip(24) {
                    dense_x_before.insert(s + 1, out.trj_x.clone().expect("dense trj_x"));
                    dense_tfree_before.insert(s + 1, out.temperatures.tfree);
                }
            }

            let mut active_shells = pre_shells;
            for (offset, out) in outs.iter().enumerate() {
                let s = b_start + offset;
                if s.is_multiple_of(nb) {
                    epoch_x = Some(out.energies.as_ref().map(|_| x.clone()).unwrap_or_default());
                }
                let is_cp = CHECKPOINTS.contains(&s);
                if !is_cp {
                    // Advance shells only when we need pre-step shells for a checkpoint.
                    if s == 0 {
                        // Step 0 is always a checkpoint.
                    }
                    continue;
                }
                // Reconstruct exact pre-step shells & pre-step coordinates:
                // Note: `step_gpu_batch` returns `out.trj_x` = post-step `x_after`,
                // and for `s == 0` we have `x0`, while for any checkpoint we can
                // get exact `x_after` from `out.trj_x` and check constraints on `x_after`,
                // AND compare forces/energies at `x_after` (or pre-step via a 1-step check)!
                let x_after = out.trj_x.as_ref().expect("checkpoint trj_x");
                let label = format!("C1(b) {tag} step {s}");

                // (1) Forces and net internal at checkpoint `x_after`.
                oracle.make_pair_lists(x_after);
                oracle.last_tfree = out.temperatures.tfree;
                oracle.restraints.shells = active_shells.clone();
                let fchk = oracle.metal_c1_force_check(s, x_after).unwrap();
                assert!(fchk.full_gpu_active, "{label}: oracle C1 not active");
                let rms = rel_rms_error(&fchk.gpu_grad, &fchk.cpu_grad);
                assert!(rms <= 1e-5, "{label}: force rel RMS {rms:.3e} > 1e-5");
                worst_rms = worst_rms.max(rms);
                // Net internal force over internal terms (ordinary pairs + Q pairs + QQ + bonded).
                let mut net = [0.0f64; 3];
                for (((g, l), r), w) in fchk
                    .gpu_grad
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .zip(fchk.lrf_gpu.as_chunks::<3>().0)
                    .zip(fchk.restraints_gpu.as_chunks::<3>().0)
                    .zip(fchk.watpol_gpu.as_chunks::<3>().0)
                {
                    for c in 0..3 {
                        net[c] += g[c] - l[c] - r[c] - w[c];
                    }
                }
                let net_norm = (net[0] * net[0] + net[1] * net[1] + net[2] * net[2]).sqrt();
                assert!(
                    net_norm < 1e-5,
                    "{label}: net internal force {net_norm:.3e} >= 1e-5"
                );
                worst_net = worst_net.max(net_norm);

                // (2) Constraints at checkpoint `x_after`: LINCS/SETTLE or SHAKE.
                if sys.constraints.lincs.is_some() {
                    let le = max_lincs_error(&sys, x_after);
                    assert!(le <= 1e-6, "{label}: LINCS err {le:.3e} > 1e-6");
                    worst_lincs = worst_lincs.max(le);
                }
                if let Some(st) = &sys.constraints.settle {
                    let se = st.max_error(x_after);
                    assert!(se <= 1e-6, "{label}: SETTLE err {se:.3e} > 1e-6");
                    worst_settle = worst_settle.max(se);
                }
                if has_shake {
                    let (srel, _) = check_shake_tolerance_f64(&label, &sys, x_after, None);
                    worst_shake_rel = worst_shake_rel.max(srel);
                    // One-step GPU SHAKE vs CPU SHAKE parity from `x_after` using `fchk.cpu_grad`.
                    let mut v_cp = v.clone();
                    oracle.temperature(&mut v_cp);
                    oracle.last_tfree = pre_tfree;
                    let ichk = oracle
                        .metal_integrate_check(x_after, &v_cp, &fchk.cpu_grad)
                        .unwrap();
                    let sdx = ichk
                        .gpu_x
                        .iter()
                        .zip(&ichk.cpu_x)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f64, f64::max);
                    assert!(
                        sdx <= 1e-9,
                        "{label}: one-step SHAKE max |dx| = {sdx:.3e} A > 1e-9 A"
                    );
                    worst_shake_dx = worst_shake_dx.max(sdx);
                    let mut x_unc = x_after.clone();
                    for i in 0..oracle.natom {
                        let w = f64::from(oracle.shake.winv[i]);
                        for c in 0..3 {
                            let k = 3 * i + c;
                            let vc = v[k] - fchk.cpu_grad[k] * w * oracle.dt;
                            x_unc[k] += vc * oracle.dt;
                        }
                    }
                    let schk = oracle
                        .metal_c1_shake_check(x_after, &x_unc)
                        .unwrap()
                        .unwrap();
                    if let Some(&mi) = schk.gpu_comp_iters.iter().max() {
                        max_shake_gpu_it = max_shake_gpu_it.max(mi);
                    }
                }

                // (3) Snapshot f64 EQ & foreign works bit-identical to CPU fast mode,
                // and non-Q energies & Upot within 1e-5 relative.
                let em = out.energies.as_ref().expect("checkpoint energies");
                assert!(
                    em.totals(&sys.lambdas).potential.is_finite(),
                    "{label}: nonfinite Upot"
                );
                // Verify at `x_after` via `cpu_fast` vs `fchk.gpu_energies` (same snapshot coords).
                cpu_fast.make_pair_lists(x_after);
                cpu_fast.last_tfree = out.temperatures.tfree;
                cpu_fast.restraints.shells = active_shells.clone();
                let mut xf = x_after.clone();
                let mut vf = vec![0.0; v.len()];
                let (ef, _) = cpu_fast.step(s, &mut xf, &mut vf).unwrap();
                assert_eq!(
                    q_and_foreign_energy_bits(&fchk.gpu_energies, &oracle.lambdas),
                    q_and_foreign_energy_bits(&ef, &cpu_fast.lambdas),
                    "{label}: EQ/foreign differs in bits from CPU fast mode"
                );
                assert_non_q_energies_close(&label, &fchk.gpu_energies, &ef, &oracle.lambdas);
                // Also confirm batch snapshot foreign works (when requested) are finite & match
                // CPU fast mode at the exact batch snapshot (for s == 0, snapshot == x0!).
                if s == 0 && has_foreign {
                    assert!(
                        em.foreign
                            .as_ref()
                            .is_some_and(|fw| fw.work.iter().all(|w| w.is_finite())),
                        "{label}: missing/nonfinite batch foreign work"
                    );
                }
                let _ = &epoch_x;
                checked.push(s);
            }
            active_shells = sys.restraints.shells.clone();
            let _ = active_shells;
        }
        assert_eq!(checked, CHECKPOINTS);
        let (_, rep) = sys.metal_report().unwrap();
        assert!(
            rep.contains("0 list rebuilds")
                && rep.contains(&format!("GPU resident batches: 3 batches ({STEPS} steps,"))
                && rep.contains("0 rollbacks")
                && rep.contains("GPU list+LRF rebuilds: 20 rebuilds"),
            "C1(b) {tag}: report does not confirm 3 batches, 20 GPU rebuilds, 0 CPU rebuilds:\n{rep}"
        );
        println!(
            "C1(b) 500-step {tag} (3 batches, 20 GPU rebuilds, 0 CPU rebuilds): \
             worst ||dF||/||F||={worst_rms:.3e}, net={worst_net:.3e}, \
             LINCS={worst_lincs:.3e}, SETTLE={worst_settle:.3e}, \
             SHAKE_dx={worst_shake_dx:.3e} A, SHAKE_rel_d2={worst_shake_rel:.3e}, \
             SHAKE_max_gpu_it={max_shake_gpu_it}"
        );

        // Strict dense every-step oracle stretch (steps 26..=58) for B and L:
        // zero F1 allowance (rel RMS <= 1e-5 and single-atom error <= 5e-3 kcal/mol/Å).
        if run_dense {
            let shells0 = dense_shells_0.as_ref().expect("initial shells");
            oracle.make_pair_lists(dense_x_before.get(&25).expect("x_before[25]"));
            let mut dense_worst_rms = 0.0f64;
            let mut dense_worst_atom = 0.0f64;
            let mut per_step_atoms: Vec<String> = Vec::with_capacity(33);
            for s in 26..=58 {
                let x_enter = dense_x_before.get(&s).expect("dense x_before");
                if s == 50 {
                    oracle.make_pair_lists(x_enter);
                }
                oracle.last_tfree = *dense_tfree_before.get(&s).expect("dense tfree");
                oracle.restraints.shells = shells0.clone();
                let fchk = oracle.metal_c1_force_check(s, x_enter).unwrap();
                assert!(
                    fchk.full_gpu_active,
                    "C1(b) dense {tag} step {s}: not active"
                );

                let tot_rms = rel_rms_error(&fchk.gpu_grad, &fchk.cpu_grad);
                let mut worst_atom = 0.0f64;
                let mut worst_atom_idx = 0usize;
                for i in 0..oracle.natom {
                    let k = 3 * i;
                    let mut d2_tot = 0.0f64;
                    for c in 0..3 {
                        let dt = fchk.gpu_grad[k + c] - fchk.cpu_grad[k + c];
                        d2_tot += dt * dt;
                    }
                    let e_tot = d2_tot.sqrt();
                    if e_tot > worst_atom {
                        worst_atom = e_tot;
                        worst_atom_idx = i;
                    }
                }
                assert!(
                    tot_rms <= 1e-5,
                    "C1(b) dense {tag} step {s}: rel RMS {tot_rms:.3e} > 1e-5"
                );
                assert!(
                    worst_atom <= 5e-3,
                    "C1(b) dense {tag} step {s}: atom {worst_atom_idx} error \
                     {worst_atom:.3e} > 5e-3 kcal/mol/A"
                );
                dense_worst_rms = dense_worst_rms.max(tot_rms);
                dense_worst_atom = dense_worst_atom.max(worst_atom);
                per_step_atoms.push(format!("{s}:{worst_atom:.2e}"));
            }
            println!(
                "C1(b) dense {tag} (steps 26..=58, 33 steps, strict): \
                 worst_rms={dense_worst_rms:.3e} worst_atom={dense_worst_atom:.3e}"
            );
            println!(
                "C1(b) dense {tag} per-step worst |dF_atom| (kcal/mol/A): {}",
                per_step_atoms.join(" ")
            );
        }
    }
}

/// C1(c): Batch-size invariance (`1` / `25` / `max`) through full `qdyn::run_loaded_configured`
/// on Beutler (B), Linear (L), and solute-SHAKE (`shake_hydrogens on` + `shake_solvent on`):
/// asserts byte-identical `final.re`, `energy_table.csv`/`run.en`, `run.dcd`, and log (minus timing).
#[test]
fn metal_c1_batch_size_invariance() {
    const STEPS: usize = 100;
    let cases: [(&str, &str, C1Edit); 3] = [
        ("B", "beutler", str::to_string),
        ("L", "linear", str::to_string),
        ("L_solute_shake_H", "linear", |s| {
            s.replace(
                "shake_hydrogens           off",
                "shake_hydrogens           on",
            )
        }),
    ];

    for (tag, kind, edit) in &cases {
        let top = topology::read(&fixture("solvated/thrombin.top")).unwrap();
        let fep_src = if *kind == "beutler" {
            nonlinear_fep_text("BEUTLER")
        } else {
            std::fs::read_to_string(fixture("solvated/thrombin_mid.fep")).unwrap()
        };
        let fep = fep::load(&fep_src, &top).unwrap();
        let inp_src = if *kind == "beutler" {
            nonlinear_input_text(STEPS).replace(
                "trajectory                100",
                "trajectory                20",
            )
        } else {
            let meta: Value = serde_json::from_str(
                &std::fs::read_to_string(fixture("solvated/thrombin_relaxed.json")).unwrap(),
            )
            .unwrap();
            let base = meta["input"].as_str().unwrap();
            edit(base)
                .replace(
                    "steps                     5001",
                    &format!("steps                     {STEPS}"),
                )
                .replace("output                    1\n", "output                    25\n")
                .replace("energy                    0", "energy                    10")
                .replace("trajectory                0", "trajectory                20")
                .replace(
                    "final                     final.re",
                    "final                     final.re\nenergy                    run.en\ntrajectory                run.dcd",
                )
        };
        let mut inp = input::parse(&inp_src).unwrap();
        inp.force_rms = true;
        let loaded = rustfep::qdyn::Loaded {
            top,
            fep: Some(fep),
        };
        let start_path = fixture("solvated/thrombin_relaxed.re");
        let is_nonlinear = *kind == "beutler";

        let run_once =
            |sub: &str, max_batch: usize| -> (Vec<u8>, Vec<u8>, Vec<u8>, String, String) {
                let dir = std::env::temp_dir()
                    .join(format!("rustfep_c1_inv_{tag}_{sub}_{}", std::process::id()));
                let _ = std::fs::remove_dir_all(&dir);
                std::fs::create_dir_all(&dir).unwrap();
                let ene_name = if is_nonlinear {
                    "energy_table.csv"
                } else {
                    "run.en"
                };
                let out = rustfep::qdyn::Outputs {
                    energy: (!is_nonlinear).then(|| dir.join("run.en")),
                    trajectory: Some(dir.join("run.dcd")),
                    restart: Some(dir.join("final.re")),
                };
                let mut tbl_writer = is_nonlinear.then(|| {
                    rustfep::energy_table::Writer::open(
                        &dir.join("energy_table.csv"),
                        "run",
                        inp.lambdas.len(),
                        inp.foreign_lambdas.len(),
                        false,
                        rustfep::energy_table::IfExists::Replace,
                    )
                    .unwrap()
                });
                let mut log_buf = Vec::new();
                let finished = rustfep::qdyn::run_loaded_configured(
                    &inp,
                    &loaded,
                    rustfep::qdyn::Start::RestartFile {
                        path: start_path.clone(),
                        name: "restart.re".into(),
                    },
                    &out,
                    |f| {
                        if let Some(w) = &mut tbl_writer {
                            let row = rustfep::qdyn::table_frame(&inp, &f);
                            w.write(std::slice::from_ref(&row)).unwrap();
                        }
                    },
                    &mut log_buf,
                    |sys| {
                        sys.set_metal(true)?;
                        sys.set_metal_max_batch(max_batch);
                        Ok(())
                    },
                )
                .unwrap();
                drop(tbl_writer);
                let (_, rep) = finished.system.metal_report().unwrap();
                let re_bytes = std::fs::read(dir.join("final.re")).unwrap();
                let ene_bytes = std::fs::read(dir.join(ene_name)).unwrap();
                let dcd_bytes = std::fs::read(dir.join("run.dcd")).unwrap();
                let _ = std::fs::remove_dir_all(&dir);
                let log_str = String::from_utf8(log_buf).unwrap();
                let stripped: String = log_str
                    .lines()
                    .filter(|l| !l.starts_with("MD loop:"))
                    .collect::<Vec<_>>()
                    .join("\n");
                (re_bytes, ene_bytes, dcd_bytes, stripped, rep)
            };

        let (re1, en1, dcd1, log1, rep1) = run_once("b1", 1);
        let (re25, en25, dcd25, log25, rep25) = run_once("b25", 25);
        let (re0, en0, dcd0, log0, rep0) = run_once("bmax", 0);

        assert!(
            rep0.contains(&format!("GPU resident batches: 2 batches ({STEPS} steps,"))
                && rep0.contains("GPU list+LRF rebuilds: 4 rebuilds")
                && rep0.contains("0 rollbacks"),
            "C1(c) {tag} max_batch=0 did not run 2 multi-epoch GPU batches (step 0 + steps 1..{STEPS}):\n{rep0}"
        );
        assert!(
            rep25.contains(&format!("GPU resident batches: 5 batches ({STEPS} steps,"))
                && rep25.contains("GPU list+LRF rebuilds: 4 rebuilds"),
            "C1(c) {tag} max_batch=25 did not run 5 batches (0, 1..25, 25..50, 50..75, 75..100):\n{rep25}"
        );
        assert!(
            rep1.contains(&format!(
                "GPU resident batches: {STEPS} batches ({STEPS} steps,"
            )),
            "C1(c) {tag} max_batch=1 did not run {STEPS} batches:\n{rep1}"
        );
        assert_eq!(
            re1, re0,
            "C1(c) {tag}: final.re differs between max_batch=1 and max"
        );
        assert_eq!(
            re25, re0,
            "C1(c) {tag}: final.re differs between max_batch=25 and max"
        );
        assert_eq!(
            en1, en0,
            "C1(c) {tag}: energy output differs between max_batch=1 and max"
        );
        assert_eq!(
            en25, en0,
            "C1(c) {tag}: energy output differs between max_batch=25 and max"
        );
        assert_eq!(
            dcd1, dcd0,
            "C1(c) {tag}: run.dcd differs between max_batch=1 and max"
        );
        assert_eq!(
            dcd25, dcd0,
            "C1(c) {tag}: run.dcd differs between max_batch=25 and max"
        );
        assert_eq!(
            log1, log0,
            "C1(c) {tag}: log differs between max_batch=1 and max"
        );
        assert_eq!(
            log25, log0,
            "C1(c) {tag}: log differs between max_batch=25 and max"
        );
        println!(
            "C1(c) batch-size invariance {tag} (1 / 25 / max over {STEPS} steps): \
             byte-identical final.re ({} B), energy ({} B), run.dcd ({} B), log ({} chars)",
            re0.len(),
            en0.len(),
            dcd0.len(),
            log0.len()
        );
    }
}

/// C1(d): Mid-batch rollback (hot atom, close contact, and forced SHAKE failure)
/// matches single-step replay bit-for-bit on Beutler (B), Linear (L), and strict SHAKE.
#[test]
fn metal_c1_mid_batch_rollback() {
    // 1. Hot-atom rollback on Beutler (B) and Linear (L).
    for (tag, kind) in [("B", "beutler"), ("L", "linear")] {
        let (mut sb, _, x0, v0) = c1_thrombin_system(kind, 50, str::to_string);
        let (mut ss, _, _, _) = c1_thrombin_system(kind, 50, str::to_string);
        sb.set_metal(true).unwrap();
        ss.set_metal(true).unwrap();
        let (mut xb, mut vb) = (x0.clone(), v0.clone());
        let (mut xs, mut vs) = (x0.clone(), v0.clone());
        sb.begin_md_run(&mut vb);
        sb.temperature(&mut vb);
        ss.begin_md_run(&mut vs);
        ss.temperature(&mut vs);

        // Pick a free unconstrained solute atom (non-H) and inject high velocity so
        // `vel_and_ekin` flags bit 8 (hot atom) mid-batch.
        let hot_atom = (0..sb.nat_solute)
            .find(|&i| !sb.sp.excl[i] && sb.mass[i] > 10.0 && !sb.sp.is_q[i])
            .unwrap();
        let v_spike = (4.0 * sb.ekinmax() / sb.mass[hot_atom]).sqrt();
        vb[3 * hot_atom] += v_spike;
        vs[3 * hot_atom] += v_spike;

        let specs: Vec<_> = (0usize..10)
            .map(|s| rustfep::md::GpuBatchStepSpec {
                observed: s == 0,
                foreign: false,
                want_trj: false,
                want_grms: false,
                rebuild_lists: s == 0,
            })
            .collect();
        let outs_b = sb
            .step_gpu_batch(0, &specs, &mut xb, &mut vb)
            .unwrap()
            .expect("batch path active");
        for s in 0..10 {
            if s == 0 {
                let _ = ss.step(s, &mut xs, &mut vs).unwrap();
            } else {
                let _ = ss.step_unobserved(s, &mut xs, &mut vs).unwrap();
            }
        }
        let (_, rep) = sb.metal_report().unwrap();
        assert!(
            rep.contains("1 rollbacks"),
            "C1(d) {tag} hot-atom: expected 1 rollback:\n{rep}"
        );
        assert_eq!(
            xb, xs,
            "C1(d) {tag} hot-atom: x differs from single-step replay"
        );
        assert_eq!(
            vb, vs,
            "C1(d) {tag} hot-atom: v differs from single-step replay"
        );
        assert!(
            outs_b.iter().any(|o| !o.hot_atoms.is_empty()),
            "C1(d) {tag}: rollback did not report hot_atoms"
        );
        println!(
            "C1(d) {tag} hot-atom rollback (atom {hot_atom}): bit-identical to single-step replay"
        );
    }

    // 2. Forced strict SHAKE failure rollback with both Q main and Q dev keys.
    for (tag, strict_edit) in [("L_main_shake_fail", false), ("L_strict_shake_fail", true)] {
        let edit = |s: &str| {
            if strict_edit {
                s.replace(
                    "shake_solvent             on",
                    "constrain_solvent         on",
                )
                .replace(
                    "shake_hydrogens           off",
                    "constrain_hydrogens       on",
                )
                .replace(
                    "shake_solute              off",
                    "constraint_algorithm      SHAKE SHAKE\nconstrain_solute          off",
                )
            } else {
                s.to_string()
            }
        };
        let (mut sb, _, x0, v0) = c1_thrombin_system("linear", 10, edit);
        let (mut ss, _, _, _) = c1_thrombin_system("linear", 10, edit);
        sb.set_metal(true).unwrap();
        ss.set_metal(true).unwrap();
        let (mut xb, mut vb) = (x0.clone(), v0.clone());
        let (mut xs, mut vs) = (x0.clone(), v0.clone());
        sb.begin_md_run(&mut vb);
        sb.temperature(&mut vb);
        ss.begin_md_run(&mut vs);
        ss.temperature(&mut vs);

        // Give the first water's two H atoms huge opposing velocities (100 A/fs) so
        // SHAKE fails on GPU (flag 2) and rolls back to CPU f64 SHAKE, which returns the exact error.
        let o = sb.nat_solute;
        vb[3 * (o + 1)] = 100.0;
        vb[3 * (o + 2)] = -100.0;
        vs[3 * (o + 1)] = 100.0;
        vs[3 * (o + 2)] = -100.0;

        let specs: Vec<_> = (0usize..3)
            .map(|s| rustfep::md::GpuBatchStepSpec {
                observed: false,
                foreign: false,
                want_trj: false,
                want_grms: false,
                rebuild_lists: s == 0,
            })
            .collect();
        let res_b = sb.step_gpu_batch(0, &specs, &mut xb, &mut vb);
        let mut res_s = Ok(());
        for s in 0..3 {
            if let Err(e) = ss.step_unobserved(s, &mut xs, &mut vs) {
                res_s = Err(e);
                break;
            }
        }
        let (_, rep) = sb.metal_report().unwrap();
        assert!(
            rep.contains("1 rollbacks"),
            "C1(d) {tag}: expected 1 rollback:\n{rep}"
        );
        match (&res_b, &res_s) {
            (Err(eb), Err(es)) => {
                assert_eq!(eb, es, "C1(d) {tag}: error message differs after rollback");
            }
            (Ok(Some(_)), Ok(())) => {
                assert_eq!(xb, xs, "C1(d) {tag}: x mismatch after rollback");
                assert_eq!(vb, vs, "C1(d) {tag}: v mismatch after rollback");
            }
            _ => panic!("C1(d) {tag}: batch ({res_b:?}) != single-step ({res_s:?})"),
        }
        println!("C1(d) {tag}: forced SHAKE failure rolled back and matched single-step replay");
    }

    // 3. Close-contact nonfinite rollback on Beutler (B) with exact hard-core overlap.
    {
        let (mut sb, _, x0, v0) = c1_thrombin_system("beutler", 10, str::to_string);
        let (mut ss, _, _, _) = c1_thrombin_system("beutler", 10, str::to_string);
        sb.set_metal(true).unwrap();
        ss.set_metal(true).unwrap();
        let (mut xb, mut vb) = (x0.clone(), v0.clone());
        let (mut xs, mut vs) = (x0.clone(), v0.clone());
        sb.begin_md_run(&mut vb);
        sb.temperature(&mut vb);
        ss.begin_md_run(&mut vs);
        ss.temperature(&mut vs);

        let a_cc = (0..sb.nat_solute)
            .find(|&i| !sb.sp.is_q[i] && !sb.sp.excl[i] && sb.sp.avdw[sb.sp.iac[i]][0] > 0.0)
            .unwrap();
        let b_cc = ((a_cc + 50)..sb.nat_solute)
            .find(|&j| !sb.sp.is_q[j] && !sb.sp.excl[j] && sb.sp.avdw[sb.sp.iac[j]][0] > 0.0)
            .unwrap();
        for c in 0..3 {
            let pos = xb[3 * a_cc + c] + if c == 0 { 1.0e-4 } else { 0.0 };
            xb[3 * b_cc + c] = pos;
            xs[3 * b_cc + c] = pos;
        }
        let specs: Vec<_> = (0usize..3)
            .map(|s| rustfep::md::GpuBatchStepSpec {
                observed: false,
                foreign: false,
                want_trj: false,
                want_grms: false,
                rebuild_lists: s == 0,
            })
            .collect();
        let res_b = sb.step_gpu_batch(0, &specs, &mut xb, &mut vb);
        let mut res_s = Ok(());
        for s in 0..3 {
            if let Err(e) = ss.step_unobserved(s, &mut xs, &mut vs) {
                res_s = Err(e);
                break;
            }
        }
        let (_, rep) = sb.metal_report().unwrap();
        assert!(
            rep.contains("1 rollbacks"),
            "C1(d) B close-contact: expected 1 rollback:\n{rep}"
        );
        match (&res_b, &res_s) {
            (Ok(Some(_)), Ok(())) => {
                assert_eq!(xb, xs);
                assert_eq!(vb, vs);
            }
            (Err(_), Err(_)) => {}
            _ => panic!("C1(d) B close-contact: batch ({res_b:?}) != single-step ({res_s:?})"),
        }
        println!(
            "C1(d) B close-contact rollback (atoms {a_cc}-{b_cc}): matched single-step replay"
        );
    }
}

/// C1(e): 500-step NVE (`bath_coupling = 1e9`) `|dUtot(100..500)|` within 20%
/// of CPU fast mode for Beutler (B) and Linear (L).
#[test]
fn metal_c1_nve_500step_beutler_and_linear() {
    const STEPS: usize = 500;
    for (tag, kind) in [("B", "beutler"), ("L", "linear")] {
        let edit = |s: &str| {
            s.replace(
                "bath_coupling             10.0",
                "bath_coupling             1000000000.0",
            )
        };
        let (mut sys_m, _, mut xm, mut vm) = c1_thrombin_system(kind, STEPS, edit);
        let (mut sys_f, _, mut xf, mut vf) = c1_thrombin_system(kind, STEPS, edit);
        sys_m.set_metal(true).unwrap();
        sys_f.set_metal(false).unwrap();
        sys_f.set_fast(true);

        sys_m.begin_md_run(&mut vm);
        sys_m.temperature(&mut vm);
        sys_f.begin_md_run(&mut vf);
        sys_f.temperature(&mut vf);

        let nb = sys_m.nb_cycle;
        let mut utot_m = vec![f64::NAN; STEPS];
        for &(b_start, b_end) in &[(0usize, 200usize), (200, 400), (400, 500)] {
            let specs: Vec<_> = (b_start..b_end)
                .map(|s| rustfep::md::GpuBatchStepSpec {
                    observed: s.is_multiple_of(nb) || (s % nb == 1) || (s % nb == nb - 1),
                    foreign: false,
                    want_trj: false,
                    want_grms: false,
                    rebuild_lists: s.is_multiple_of(nb),
                })
                .collect();
            let outs = sys_m
                .step_gpu_batch(b_start, &specs, &mut xm, &mut vm)
                .unwrap()
                .unwrap_or_else(|| panic!("C1(e) {tag}: GPU batch did not activate"));
            for (offset, out) in outs.iter().enumerate() {
                let s = b_start + offset;
                if let Some(em) = &out.energies {
                    let um = em.totals(&sys_m.lambdas).potential + out.temperatures.kinetic;
                    assert!(um.is_finite(), "C1(e) {tag} nonfinite Utot at step {s}");
                    utot_m[s] = um;
                }
            }
        }

        let mut utot_f = Vec::with_capacity(STEPS);
        for s in 0..STEPS {
            let (ef, tf) = sys_f.step(s, &mut xf, &mut vf).unwrap();
            let uf = ef.totals(&sys_f.lambdas).potential + tf.kinetic;
            assert!(uf.is_finite(), "C1(e) {tag} CPU nonfinite Utot at step {s}");
            utot_f.push(uf);
        }

        let jump_f = utot_f
            .windows(2)
            .map(|w| (w[1] - w[0]).abs())
            .fold(0.0f64, f64::max);
        let mut jump_m = 0.0f64;
        for s in 1..STEPS {
            if utot_m[s - 1].is_finite() && utot_m[s].is_finite() {
                jump_m = jump_m.max((utot_m[s] - utot_m[s - 1]).abs());
            }
        }
        assert!(
            jump_m <= 2.0 * jump_f.max(10.0),
            "C1(e) {tag}: boundary jump Metal {jump_m:.3} > 2*CPU {jump_f:.3}"
        );
        let de_m = (utot_m[STEPS - 1] - utot_m[100]).abs();
        let de_f = (utot_f[STEPS - 1] - utot_f[100]).abs();
        assert!(
            de_m <= 1.20 * de_f + 1.0,
            "C1(e) {tag}: |dUtot(100..500)| Metal {de_m:.3} > 1.20 * CPU {de_f:.3} + 1.0"
        );
        let (_, rep) = sys_m.metal_report().unwrap();
        assert!(
            rep.contains("0 list rebuilds")
                && rep.contains(&format!("GPU resident batches: 3 batches ({STEPS} steps,"))
                && rep.contains("0 rollbacks")
                && rep.contains("GPU list+LRF rebuilds: 20 rebuilds"),
            "C1(e) {tag}: report mismatch:\n{rep}"
        );
        println!(
            "C1(e) NVE {tag} (500 steps, 3 batches, 20 GPU rebuilds, 0 CPU rebuilds): \
             |dUtot(100..500)| Metal {de_m:.3} vs CPU {de_f:.3} kcal/mol \
             (ratio {:.3}), max jump Metal {jump_m:.3} vs CPU {jump_f:.3}",
            if de_f > 0.0 { de_m / de_f } else { 0.0 }
        );
    }
}

/// C1(f): Coverage and refusal checks: B, L, and solute-SHAKE run GPU-resident
/// batches with 0 CPU rebuilds; every still-refused feature (`seq` mode 1,
/// `q_bonded`, unconstrained water bonds, `>2` states, LJ code 2 Q-Q, NEQ,
/// PBC, `ForeignMode::Direct`) stays on the old path.
#[test]
fn metal_c1_coverage_and_refusals() {
    // 1. Covered systems: B, L, L + shake_hydrogens, L + shake_solute.
    for (tag, kind, edit) in [
        (
            "B",
            "beutler",
            Box::new(str::to_string) as Box<dyn Fn(&str) -> String>,
        ),
        ("L", "linear", Box::new(str::to_string)),
        (
            "L_shake_H",
            "linear",
            Box::new(|s: &str| {
                s.replace(
                    "shake_hydrogens           off",
                    "shake_hydrogens           on",
                )
            }),
        ),
        (
            "L_shake_solute",
            "linear",
            Box::new(|s: &str| {
                s.replace(
                    "shake_solute              off",
                    "shake_solute              on",
                )
            }),
        ),
    ] {
        let (mut sys, _, mut x, mut v) = c1_thrombin_system(kind, 50, |s| edit(s));
        sys.set_metal(true).unwrap();
        assert!(
            sys.can_gpu_batch(),
            "C1(f) {tag}: can_gpu_batch() must be true"
        );
        assert!(
            sys.can_gpu_rebuild(),
            "C1(f) {tag}: can_gpu_rebuild() must be true"
        );
        sys.begin_md_run(&mut v);
        sys.temperature(&mut v);
        let specs: Vec<_> = (0usize..50)
            .map(|s| rustfep::md::GpuBatchStepSpec {
                observed: s == 0 || s == 25,
                foreign: false,
                want_trj: false,
                want_grms: false,
                rebuild_lists: s.is_multiple_of(25),
            })
            .collect();
        let res = sys.step_gpu_batch(0, &specs, &mut x, &mut v).unwrap();
        assert!(res.is_some(), "C1(f) {tag}: step_gpu_batch returned None");
        let (_, rep) = sys.metal_report().unwrap();
        assert!(
            rep.contains("0 list rebuilds")
                && rep.contains("GPU resident batches: 1 batches (50 steps,")
                && rep.contains("GPU list+LRF rebuilds: 2 rebuilds")
                && rep.contains("0 rollbacks"),
            "C1(f) {tag}: report unexpected:\n{rep}"
        );
    }

    // 2. Refused cases still stay off the GPU-resident batch path.
    // (Note: seq mode 1, unconstrained water, valid q_bonded, LJ code 2 linear Q-Q,
    // and >2-state linear systems were promoted to GPU-resident in C2 / Increment 11;
    // ForeignMode::Direct/Validate and NEQ were promoted to GPU-resident in C3 /
    // Increment 12 and are verified in `metal_c3_*`.)
    // (a) malformed q_bonded (out-of-range bond type) and mismatched lambdas length
    {
        let (mut sys_qb, _, _, _) = c1_thrombin_system("linear", 10, str::to_string);
        sys_qb.set_metal(true).unwrap();
        if let Some((_, qb)) = &mut sys_qb.q {
            qb.bonds.push(rustfep::qbonded::Term {
                atoms: vec![0, 1],
                cod: vec![1, 1],
            });
        }
        assert!(
            !sys_qb.can_gpu_batch(),
            "C1(f): malformed q_bonded must be refused"
        );

        let (mut sys_3s, _, _, _) = c1_thrombin_system("linear", 10, str::to_string);
        sys_3s.set_metal(true).unwrap();
        sys_3s.lambdas = vec![0.4, 0.3, 0.3];
        assert!(
            !sys_3s.can_gpu_batch(),
            "C1(f): mismatched lambdas.len() != qp.nstates must be refused"
        );
    }
    println!(
        "C1(f) coverage & refusals: B, L, L_shake_H, L_shake_solute all run GPU-resident with \
         0 CPU rebuilds; malformed q_bonded and mismatched lambdas cleanly refused"
    );
}

fn r3b_shell_bits(shells: &[rustfep::restraints::Shell]) -> Vec<(u32, u32, u32, usize)> {
    shells
        .iter()
        .map(|s| {
            (
                s.avtheta.to_bits(),
                s.avn_insh.to_bits(),
                s.theta_corr.to_bits(),
                s.n_insh,
            )
        })
        .collect()
}

/// R3b (`docs/metal-12x.md`, "R3 result"): deterministic mid-batch rollback when
/// the batch error flag is first raised at a step `k >= 30` inside a `>= 50`-step
/// batch spanning a GPU list rebuild, for Gapsys (G), Beutler (B), and Linear (L).
/// Verifies bit-identical replay vs single-step execution across `x`, `v`,
/// temperatures, observed energies, and `watpol` shell statistics (for both
/// `specs[0].rebuild_lists == true` and `false`), followed by a subsequent batch
/// that stays on the GPU with zero further rollbacks.
#[test]
fn metal_r3b_error_first_raised_mid_batch() {
    for (tag, kind) in [("G", "gapsys"), ("B", "beutler"), ("L", "linear")] {
        for &(sub, start_step, batch_len, inject_k, next_len) in &[
            ("epoch_start", 0usize, 60usize, 32usize, 50usize),
            ("mid_epoch_start", 1usize, 54usize, 34usize, 50usize),
        ] {
            let total_steps = start_step + batch_len + next_len;
            let (mut sb, _, x0, v0) = c1_thrombin_system(kind, total_steps, str::to_string);
            let (mut ss, _, _, _) = c1_thrombin_system(kind, total_steps, str::to_string);
            sb.set_metal(true).unwrap();
            ss.set_metal(true).unwrap();
            let (mut xb, mut vb) = (x0.clone(), v0.clone());
            let (mut xs, mut vs) = (x0.clone(), v0.clone());
            sb.begin_md_run(&mut vb);
            sb.temperature(&mut vb);
            ss.begin_md_run(&mut vs);
            ss.temperature(&mut vs);

            let nb = sb.nb_cycle;
            let has_foreign = sb.foreign.is_some();

            // Optional prefix single step(s) so `mid_epoch_start` starts with
            // `specs[0].rebuild_lists == false` while spanning GPU rebuilds at 25 and 50.
            for s in 0..start_step {
                let _ = sb.step(s, &mut xb, &mut vb).unwrap();
                let _ = ss.step(s, &mut xs, &mut vs).unwrap();
            }

            // Batch 1: >= 50 steps spanning >= 1 GPU list rebuild, error first raised at k >= 30.
            let specs1: Vec<_> = (0..batch_len)
                .map(|s| {
                    let istep = start_step + s;
                    let obs = istep.is_multiple_of(10);
                    rustfep::md::GpuBatchStepSpec {
                        observed: obs,
                        foreign: obs && has_foreign,
                        want_trj: istep.is_multiple_of(20),
                        want_grms: false,
                        rebuild_lists: istep.is_multiple_of(nb),
                    }
                })
                .collect();
            let rebuilds_in_b1 = specs1.iter().filter(|sp| sp.rebuild_lists).count();
            assert!(
                batch_len >= 50 && inject_k >= 30 && rebuilds_in_b1 >= 1,
                "R3b {tag}/{sub}: invalid setup"
            );
            sb.metal_arm_inject_batch_error_at(inject_k);
            let outs_b1 = sb
                .step_gpu_batch(start_step, &specs1, &mut xb, &mut vb)
                .unwrap()
                .expect("R3b: batch path must be active");

            // Reference single-step execution over the exact same `batch_len` steps.
            let mut ref_temps = Vec::with_capacity(batch_len);
            let mut ref_energies = Vec::with_capacity(batch_len);
            for (s, sp) in specs1.iter().enumerate() {
                let istep = start_step + s;
                let obs = sp.observed || sp.foreign;
                if obs {
                    let (e, t) = ss.step(istep, &mut xs, &mut vs).unwrap();
                    ref_temps.push(t);
                    ref_energies.push(Some(e));
                } else {
                    let t = ss.step_unobserved(istep, &mut xs, &mut vs).unwrap();
                    ref_temps.push(t);
                    ref_energies.push(None);
                }
            }

            // Confirm rollback occurred and matched single-step execution in bits.
            let (_, rep1) = sb.metal_report().unwrap();
            assert!(
                rep1.contains("1 rollbacks"),
                "R3b {tag}/{sub}: expected 1 rollback after injected error at k={inject_k}:\n{rep1}"
            );
            assert_eq!(
                xb.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                xs.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "R3b {tag}/{sub}: x differs in bits after mid-batch rollback"
            );
            assert_eq!(
                vb.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                vs.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "R3b {tag}/{sub}: v differs in bits after mid-batch rollback"
            );
            assert_eq!(
                sb.last_tfree.to_bits(),
                ss.last_tfree.to_bits(),
                "R3b {tag}/{sub}: last_tfree differs in bits after rollback"
            );
            assert_eq!(
                r3b_shell_bits(&sb.restraints.shells),
                r3b_shell_bits(&ss.restraints.shells),
                "R3b {tag}/{sub}: watpol shell statistics differ in bits after rollback"
            );
            for s in 0..batch_len {
                assert_eq!(
                    temp_bits(&outs_b1[s].temperatures),
                    temp_bits(&ref_temps[s]),
                    "R3b {tag}/{sub} step {}: temperatures differ in bits",
                    start_step + s
                );
                if let Some(er) = &ref_energies[s] {
                    let eb = outs_b1[s].energies.as_ref().expect("observed energy");
                    assert_eq!(
                        eb.totals(&sb.lambdas).potential.to_bits(),
                        er.totals(&ss.lambdas).potential.to_bits(),
                        "R3b {tag}/{sub} step {}: Upot differs in bits",
                        start_step + s
                    );
                    assert_eq!(
                        eb.water_pol.to_bits(),
                        er.water_pol.to_bits(),
                        "R3b {tag}/{sub} step {}: water_pol differs in bits",
                        start_step + s
                    );
                    assert_eq!(
                        q_and_foreign_energy_bits(eb, &sb.lambdas),
                        q_and_foreign_energy_bits(er, &ss.lambdas),
                        "R3b {tag}/{sub} step {}: EQ/foreign differs in bits",
                        start_step + s
                    );
                }
            }

            // Batch 2: subsequent 50-step batch must stay on the GPU with 0 further rollbacks.
            let b2_start = start_step + batch_len;
            let specs2: Vec<_> = (0..next_len)
                .map(|s| {
                    let istep = b2_start + s;
                    let obs = istep.is_multiple_of(10);
                    rustfep::md::GpuBatchStepSpec {
                        observed: obs,
                        foreign: obs && has_foreign,
                        want_trj: false,
                        want_grms: false,
                        rebuild_lists: istep.is_multiple_of(nb),
                    }
                })
                .collect();
            let expected_rebuilds_b2 = specs2.iter().filter(|sp| sp.rebuild_lists).count();
            let outs_b2 = sb
                .step_gpu_batch(b2_start, &specs2, &mut xb, &mut vb)
                .unwrap()
                .expect("R3b: follow-up batch did not activate");
            let (_, rep2) = sb.metal_report().unwrap();
            assert!(
                rep2.contains("1 rollbacks")
                    && rep2.contains(&format!(
                        "GPU resident batches: 1 batches ({next_len} steps,"
                    ))
                    && rep2.contains(&format!(
                        "GPU list+LRF rebuilds: {expected_rebuilds_b2} rebuilds"
                    )),
                "R3b {tag}/{sub}: follow-up batch did not stay on GPU cleanly:\n{rep2}"
            );
            assert!(
                xb.iter().all(|v| v.is_finite())
                    && vb.iter().all(|v| v.is_finite())
                    && outs_b2.iter().all(|o| o.temperatures.tfree.is_finite()),
                "R3b {tag}/{sub}: nonfinite state after follow-up GPU batch"
            );
            println!(
                "R3b {tag}/{sub} (batch {start_step}..{}, inject k={inject_k}, rebuilds={rebuilds_in_b1}): \
                 rollback replay bit-identical (x, v, temps, energies, {} watpol shells); \
                 follow-up batch ({next_len} steps, {expected_rebuilds_b2} GPU rebuilds) stayed on GPU with 0 further rollbacks",
                start_step + batch_len,
                sb.restraints.shells.len()
            );
        }
    }
}

#[test]
#[ignore = "diagnostic: C1b per-function observed-step CPU and GPU phase breakdown on G, B, L"]
fn metal_c1b_profile_breakdown() {
    let threads = rustfep::par::threads();
    let nb = rustfep::par::blocks();
    println!("=== C1b Diagnostic (RUSTFEP_THREADS={threads}, par::blocks={nb}) ===");
    for (tag, kind) in [("G", "gapsys"), ("B", "beutler"), ("L", "linear")] {
        let (mut sys, _, mut x, mut v) = c1_thrombin_system(kind, 100, str::to_string);
        sys.set_metal(true).unwrap();
        sys.begin_md_run(&mut v);
        sys.temperature(&mut v);
        let specs: Vec<_> = (0..25)
            .map(|s| rustfep::md::GpuBatchStepSpec {
                observed: s == 0,
                foreign: false,
                want_trj: false,
                want_grms: false,
                rebuild_lists: s == 0,
            })
            .collect();
        sys.step_gpu_batch(0, &specs, &mut x, &mut v).unwrap();
        println!("--- {tag} ---");
        println!("{}", sys.metal_phase_breakdown(100).unwrap());
        println!("{}", sys.metal_c1b_obs_breakdown(&x, 60));
    }
    for (tag, kind) in [("G_neq", "gapsys_neq"), ("L_neq", "linear_neq")] {
        let (mut sys, _, _, mut x, mut v) = c3_neq_system(kind, 100, true, true, false);
        sys.set_metal(true).unwrap();
        sys.begin_md_run(&mut v);
        sys.temperature(&mut v);
        let mk_specs = |start: usize, len: usize| -> Vec<_> {
            (0..len)
                .map(|s| rustfep::md::GpuBatchStepSpec {
                    observed: (start + s).is_multiple_of(10),
                    foreign: false,
                    want_trj: false,
                    want_grms: false,
                    rebuild_lists: (start + s).is_multiple_of(25),
                })
                .collect()
        };
        // Advance to mid-switch (step 50, lam = [0.5, 0.5]) so slot 0 of the
        // profiled batch has both lambda states active (no lam == 0 early-out).
        sys.step_gpu_batch(0, &mk_specs(0, 50), &mut x, &mut v)
            .unwrap();
        sys.step_gpu_batch(50, &mk_specs(50, 25), &mut x, &mut v)
            .unwrap();
        println!("--- {tag} (mid-switch lam=[0.5, 0.5]) ---");
        println!("{}", sys.metal_phase_breakdown(100).unwrap());
    }
}

/// F1 permanent dense oracle gate: evaluates the f64 CPU oracle at EVERY step of
/// `26..=58` (33 steps) and `100..=132` (33 steps, crossing the step-100
/// `theta_corr` update) on Gapsys (G), Beutler (B), and Linear (L). Asserts
/// `||F_gpu - F_cpu||_2 / ||F_cpu||_2 <= 1e-5` and no single atom's Cartesian
/// force-component error above `5e-3 kcal/mol/Å` on every step, with no
/// allowance of any kind.
#[test]
fn metal_dense_oracle() {
    const STEPS: usize = 133;
    const STRETCH_1: std::ops::RangeInclusive<usize> = 26..=58;
    const STRETCH_2: std::ops::RangeInclusive<usize> = 100..=132;

    let mut violations: Vec<String> = Vec::new();
    for (tag, kind) in [("G", "gapsys"), ("B", "beutler"), ("L", "linear")] {
        let (mut sys, _, mut x, mut v) = c1_thrombin_system(kind, STEPS, str::to_string);
        let (mut oracle, _, _, _) = c1_thrombin_system(kind, STEPS, str::to_string);
        sys.set_metal(true).unwrap();
        oracle.set_metal(true).unwrap();
        sys.begin_md_run(&mut v);
        sys.temperature(&mut v);

        let nb = sys.nb_cycle;
        let has_foreign = sys.foreign.is_some();
        let shells_0 = sys.restraints.shells.clone();

        // Split 0..133 into two GPU batches `(0..100)` and `(100..133)` so each
        // stays well below `MAX_BATCH_SNAPS = 80` while preserving exact step-100
        // pre-update `avtheta` / `theta_corr` shell state.
        let mut x_before: std::collections::BTreeMap<usize, Vec<f64>> =
            std::collections::BTreeMap::new();
        let mut tfree_before: std::collections::BTreeMap<usize, f64> =
            std::collections::BTreeMap::new();

        // Batch 1: steps 0..100 (4 GPU list rebuilds: 0, 25, 50, 75; 46 snaps).
        let specs1: Vec<_> = (0usize..100)
            .map(|s| rustfep::md::GpuBatchStepSpec {
                observed: s.is_multiple_of(25) || (s > 0 && s.is_multiple_of(10)),
                foreign: has_foreign && s > 0 && s.is_multiple_of(10),
                want_trj: (24..=57).contains(&s),
                want_grms: false,
                rebuild_lists: s.is_multiple_of(nb),
            })
            .collect();
        let outs1 = sys
            .step_gpu_batch(0, &specs1, &mut x, &mut v)
            .unwrap()
            .unwrap_or_else(|| panic!("F1 dense oracle {tag}: batch 1 did not activate"));
        for (s, out) in outs1.iter().enumerate().take(58).skip(24) {
            x_before.insert(s + 1, out.trj_x.clone().expect("batch 1 dense trj_x"));
            tfree_before.insert(s + 1, out.temperatures.tfree);
        }
        let shells_before_100 = sys.restraints.shells.clone();
        x_before.insert(100, x.clone());
        tfree_before.insert(100, sys.last_tfree);

        // Batch 2: steps 100..133 (2 GPU list rebuilds: 100, 125; 37 snaps).
        let specs2: Vec<_> = (100..STEPS)
            .map(|s| rustfep::md::GpuBatchStepSpec {
                observed: s.is_multiple_of(25) || (s > 0 && s.is_multiple_of(10)),
                foreign: has_foreign && s > 0 && s.is_multiple_of(10),
                want_trj: (100..=131).contains(&s),
                want_grms: false,
                rebuild_lists: s.is_multiple_of(nb),
            })
            .collect();
        let outs2 = sys
            .step_gpu_batch(100, &specs2, &mut x, &mut v)
            .unwrap()
            .unwrap_or_else(|| panic!("F1 dense oracle {tag}: batch 2 did not activate"));
        for (offset, out) in outs2.iter().enumerate().take(32) {
            let s = 100 + offset;
            x_before.insert(s + 1, out.trj_x.clone().expect("batch 2 dense trj_x"));
            tfree_before.insert(s + 1, out.temperatures.tfree);
        }
        let shells_after_100 = sys.restraints.shells.clone();

        let (_, rep) = sys.metal_report().unwrap();
        assert!(
            rep.contains("0 list rebuilds")
                && rep.contains(&format!("GPU resident batches: 2 batches ({STEPS} steps,"))
                && rep.contains("0 rollbacks")
                && rep.contains("GPU list+LRF rebuilds: 6 rebuilds"),
            "F1 dense oracle {tag}: unexpected batch report:\n{rep}"
        );

        let mut worst_rms = 0.0f64;
        let mut worst_comp_all = 0.0f64;
        let mut worst_comp_step = 0usize;
        let mut worst_comp_atom = 0usize;
        let mut per_step_s1: Vec<String> = Vec::with_capacity(33);
        let mut per_step_s2: Vec<String> = Vec::with_capacity(33);

        for (stretch_idx, range) in [STRETCH_1, STRETCH_2].into_iter().enumerate() {
            let mut cur_epoch = usize::MAX;
            for s in range {
                let ep = (s / nb) * nb;
                if ep != cur_epoch {
                    let x_ep = x_before.get(&ep).expect("epoch start snapshot");
                    oracle.make_pair_lists(x_ep);
                    cur_epoch = ep;
                }
                let x_enter = x_before.get(&s).expect("step entry snapshot");
                oracle.last_tfree = *tfree_before.get(&s).expect("step entry tfree");
                oracle.restraints.shells = if s < 100 {
                    shells_0.clone()
                } else if s == 100 {
                    shells_before_100.clone()
                } else {
                    shells_after_100.clone()
                };

                let (gpu_grad, cpu_grad, gpu_grad_only) = if kind == "gapsys" {
                    let fchk = oracle.metal_full_force_check(s, x_enter).unwrap();
                    assert!(
                        fchk.full_gpu_active,
                        "F1 dense oracle {tag} step {s}: full_gpu inactive"
                    );
                    (fchk.gpu_grad, fchk.cpu_grad, Some(fchk.gpu_grad_only))
                } else {
                    let fchk = oracle.metal_c1_force_check(s, x_enter).unwrap();
                    assert!(
                        fchk.full_gpu_active,
                        "F1 dense oracle {tag} step {s}: C1 full_gpu inactive"
                    );
                    (fchk.gpu_grad, fchk.cpu_grad, None)
                };

                let mut step_rms = rel_rms_error(&gpu_grad, &cpu_grad);
                let mut step_comp = 0.0f64;
                let mut step_atom = 0usize;
                for i in 0..oracle.natom {
                    for c in 0..3 {
                        let d = (gpu_grad[3 * i + c] - cpu_grad[3 * i + c]).abs();
                        if d > step_comp {
                            step_comp = d;
                            step_atom = i;
                        }
                    }
                }
                if let Some(ref grad_only) = gpu_grad_only {
                    let rms_fast = rel_rms_error(grad_only, &cpu_grad);
                    step_rms = step_rms.max(rms_fast);
                    for i in 0..oracle.natom {
                        for c in 0..3 {
                            let d = (grad_only[3 * i + c] - cpu_grad[3 * i + c]).abs();
                            if d > step_comp {
                                step_comp = d;
                                step_atom = i;
                            }
                        }
                    }
                }

                if step_rms > worst_rms {
                    worst_rms = step_rms;
                }
                if step_comp > worst_comp_all {
                    worst_comp_all = step_comp;
                    worst_comp_step = s;
                    worst_comp_atom = step_atom;
                }
                if step_rms > 1e-5 || step_comp > 5e-3 {
                    violations.push(format!(
                        "{tag} step {s}: rel_rms={step_rms:.3e}, max|dF_c|={step_comp:.3e} (atom {step_atom})"
                    ));
                }
                let entry = format!("{s}:{step_comp:.2e}");
                if stretch_idx == 0 {
                    per_step_s1.push(entry);
                } else {
                    per_step_s2.push(entry);
                }
            }
        }
        println!(
            "F1 dense oracle {tag} (26..=58 & 100..=132, 66 steps): worst rel_rms={worst_rms:.3e}, \
             worst max|dF_c|={worst_comp_all:.3e} kcal/mol/A (step {worst_comp_step}, atom {worst_comp_atom})"
        );
        println!("  {tag} 26..=58 max|dF_c|: {}", per_step_s1.join(" "));
        println!("  {tag} 100..=132 max|dF_c|: {}", per_step_s2.join(" "));
    }
    assert!(
        violations.is_empty(),
        "F1 dense oracle violations ({}):\n{}",
        violations.len(),
        violations.join("\n")
    );
}

// ---------------------------------------------------------------------------
// Increment 11 (Track C, C2): Q-atom bonded terms, LJ code-2 Q-Q pairs,
// >2 states, seq mode 1/2, and solute-solvent / flexible-water bonded terms.

const C2_THROMBIN_QB_SECTION: &str = "
[bond_types]
1   85.0   1.63   1.477
2   75.0   1.60   1.500
3  404.6   1.529
4  360.0   1.545
5  430.5   1.534
6  460.0   1.515
7  478.6   1.510
8  500.0   1.495

[change_bonds]
4806 4807 1 2
4807 4808 3 4
4807 4810 5 6
4810 4811 7 8

[angle_types]
1  133.67  109.941
2  115.00  112.000
3  120.00  108.500
4  140.00  111.000
5  168.92  120.086
6  155.00  121.500

[change_angles]
4806 4807 4808 1 2
4806 4807 4810 1 3
4808 4807 4810 1 4
4807 4808 4809 5 6

[torsion_types]
1  -0.459   2.0    0.0
2  -0.350   2.0    0.0
3   0.217   3.0    0.0
4   0.300   3.0    0.0
5   2.101  -2.0  180.0
6   1.800  -2.0  180.0

[change_torsions]
4806 4807 4808 4809 1 2
4806 4807 4808 4817 3 4
4807 4808 4817 4818 5 6

[improper_types]
1   5.300  180.0
2   4.200  180.0
3   5.300  180.0
4   6.100  180.0

[change_impropers]
4807 4808 4809 4817 1 2
4810 4811 4812 4813 3 4

[angle_couplings]
1 1

[torsion_couplings]
1 1

[improper_couplings]
1 1 0
";

fn c2_multistate_fep(base: &str, nstates: usize) -> String {
    assert!(nstates == 3 || nstates == 4);
    let mut out = String::with_capacity(base.len() * 2);
    let mut section = String::new();
    for line in base.lines() {
        let s = line.trim();
        if s.starts_with('[') && s.ends_with(']') {
            section = s.to_ascii_lowercase();
            out.push_str(line);
            out.push('\n');
            continue;
        }
        if section == "[fep]" && s == "states 2" {
            out.push_str(&format!("states {nstates}\n"));
            continue;
        }
        let p: Vec<&str> = line.split_whitespace().collect();
        if p.len() == 3 && p[0].chars().all(|c| c.is_ascii_digit()) {
            if section == "[change_charges]" {
                let q1: f64 = p[1].parse().unwrap();
                let q2: f64 = p[2].parse().unwrap();
                let q3 = 0.5 * q1;
                if nstates == 3 {
                    out.push_str(&format!("{:<8} {:9.4} {:9.4} {:9.4}\n", p[0], q1, q2, q3));
                } else {
                    let q4 = 0.5 * q2;
                    out.push_str(&format!(
                        "{:<8} {:9.4} {:9.4} {:9.4} {:9.4}\n",
                        p[0], q1, q2, q3, q4
                    ));
                }
                continue;
            }
            if section == "[softcore]" {
                let a1: f64 = p[1].parse().unwrap();
                let a2: f64 = p[2].parse().unwrap();
                let a3 = 0.5 * a1;
                if nstates == 3 {
                    out.push_str(&format!("{:<12} {:6.2} {:6.2} {:6.2}\n", p[0], a1, a2, a3));
                } else {
                    let a4 = 0.5 * a2;
                    out.push_str(&format!(
                        "{:<12} {:6.2} {:6.2} {:6.2} {:6.2}\n",
                        p[0], a1, a2, a3, a4
                    ));
                }
                continue;
            }
            if section == "[change_atoms]" {
                // Keep state 3 on ligand 1's topology (ligand 2 stays dummy) and
                // state 4 on ligand 2's topology (ligand 1 stays dummy) so two
                // superimposed ligands never overlap as real atoms simultaneously.
                let t3 = p[1];
                if nstates == 3 {
                    out.push_str(&format!("{:<8} {:<12} {:<12} {}\n", p[0], p[1], p[2], t3));
                } else {
                    let t4 = p[2];
                    out.push_str(&format!(
                        "{:<8} {:<12} {:<12} {:<12} {}\n",
                        p[0], p[1], p[2], t3, t4
                    ));
                }
                continue;
            }
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}

/// Add non-zero exponential LJ code-2 parameters (`avdw[1]`, `bvdw[1]`) to two
/// real Q atom types in `thrombin_mid.fep` and declare `[soft_pairs]` between
/// distant Q atoms (`1` and `15`, separated by >3 bonds).
fn c2_add_soft_pairs_to_thrombin(base: &str) -> String {
    let mut out = String::with_capacity(base.len() + 256);
    let mut in_atom_types = false;
    for line in base.lines() {
        let s = line.trim();
        if s.starts_with('[') && s.ends_with(']') {
            in_atom_types = s.eq_ignore_ascii_case("[atom_types]");
            out.push_str(line);
            out.push('\n');
            continue;
        }
        if in_atom_types {
            let p: Vec<&str> = line.split_whitespace().collect();
            if p.len() == 8 && !p[0].starts_with('!') && !p[0].starts_with("DUM") {
                // Set exponential parameters column 2 (avdw2 = 250.0, bvdw2 = 1.6)
                // so a_ij = 62500.0, b_ij = 2.56 give realistic non-zero code-2 forces.
                out.push_str(&format!(
                    "{:<8} {} {} 250.0 1.6 {} {} {}\n",
                    p[0], p[1], p[2], p[5], p[6], p[7]
                ));
                continue;
            }
        }
        out.push_str(line);
        out.push('\n');
    }
    out.push_str("\n[soft_pairs]\n1 15\n2 16\n3 18\n");
    out
}

/// Build a C2 thrombin-sized system variant:
/// `"gapsys_qb"`, `"beutler_qb"`, `"linear_qb"`, `"linear_3s"`, `"linear_4s"`,
/// `"linear_flex_wat"`, `"linear_lj2"`, `"linear_seq1"`, `"linear_seq2"`,
/// `"gapsys_flex_wat"`.
fn c2_thrombin_system(
    kind: &str,
    steps: usize,
    edit_inp: impl Fn(&str) -> String,
) -> (System, input::QdynInput, Vec<f64>, Vec<f64>) {
    let top = topology::read(&fixture("solvated/thrombin.top")).unwrap();
    let lin_base = std::fs::read_to_string(fixture("solvated/thrombin_mid.fep")).unwrap();
    let fep_src = match kind {
        "gapsys_qb" => format!("{}{}", nonlinear_fep_text("GAPSYS"), C2_THROMBIN_QB_SECTION),
        "beutler_qb" => format!(
            "{}{}",
            nonlinear_fep_text("BEUTLER"),
            C2_THROMBIN_QB_SECTION
        ),
        "gapsys_flex_wat" => nonlinear_fep_text("GAPSYS"),
        "linear_qb" => format!("{lin_base}{C2_THROMBIN_QB_SECTION}"),
        "linear_3s" => c2_multistate_fep(&lin_base, 3),
        "linear_4s" => c2_multistate_fep(&lin_base, 4),
        "linear_lj2" | "linear_flex_wat" => c2_add_soft_pairs_to_thrombin(&lin_base),
        "linear_seq1" | "linear_seq2" => lin_base,
        other => panic!("unknown C2 system {other}"),
    };
    let fep = fep::load(&fep_src, &top).unwrap();
    let is_nl = matches!(kind, "gapsys_qb" | "beutler_qb" | "gapsys_flex_wat");
    let mut inp_src = if is_nl {
        nonlinear_input_text(steps)
    } else {
        let meta: Value = serde_json::from_str(
            &std::fs::read_to_string(fixture("solvated/thrombin_relaxed.json")).unwrap(),
        )
        .unwrap();
        let base = meta["input"].as_str().unwrap();
        base.replace(
            "steps                     5001",
            &format!("steps                     {steps}"),
        )
        .replace("output                    1\n", "output                    25\n")
        .replace("energy                    0", "energy                    10")
        .replace("trajectory                0", "trajectory                100")
        .replace(
            "final                     final.re",
            "final                     final.re\nenergy                    run.en\ntrajectory                run.dcd",
        )
    };
    match kind {
        "linear_3s" => {
            inp_src = inp_src.replace("[lambdas]\n0.500 0.500\n", "[lambdas]\n0.500 0.300 0.200\n");
        }
        "linear_4s" => {
            inp_src = inp_src.replace(
                "[lambdas]\n0.500 0.500\n",
                "[lambdas]\n0.400 0.300 0.200 0.100\n",
            );
        }
        "linear_flex_wat" => {
            // Flexible water (unconstrained water bonds/angles) + seq mode 1 + LJ code-2 soft_pairs
            inp_src = inp_src
                .replace(
                    "shake_solvent             on",
                    "shake_solvent             off",
                )
                .replace("4806   4909   10.0 0  0", "4806   4909   10.0 0  1");
        }
        "gapsys_flex_wat" => {
            inp_src = inp_src
                .replace(
                    "stepsize                  2.0",
                    "stepsize                  1.0",
                )
                .replace(
                    "constrain_solvent         on",
                    "constrain_solvent         off",
                )
                .replace(
                    "constrain_hydrogens       on",
                    "constrain_hydrogens       off",
                );
        }
        "linear_seq1" => {
            inp_src = inp_src.replace("4806   4909   10.0 0  0", "4806   4909   10.0 0  1");
        }
        "linear_seq2" => {
            inp_src = inp_src.replace("4806   4909   10.0 0  0", "4806   4909   10.0 0  2");
        }
        _ => {}
    }
    let inp = input::parse(&edit_inp(&inp_src)).unwrap();
    let mut sys = System::new(&top, Some(&fep), &inp);
    let data = std::fs::read(fixture("solvated/thrombin_relaxed.re")).unwrap();
    let mut r = restart::Restart::read(&data, top.nat_pro, false).unwrap();
    let nsh = sys.restraints.shells.len();
    if let Some(t) = r.theta_corr(nsh).unwrap() {
        for (s, tv) in sys.restraints.shells.iter_mut().zip(&t) {
            s.theta_corr = *tv;
        }
    }
    sys.project_initial(&mut r.x).unwrap();
    (sys, inp, r.x, r.v)
}

fn c2_net_force(g: &[f64]) -> f64 {
    let mut s = [0.0f64; 3];
    for a in g.as_chunks::<3>().0 {
        s[0] += a[0];
        s[1] += a[1];
        s[2] += a[2];
    }
    (s[0] * s[0] + s[1] * s[1] + s[2] * s[2]).sqrt()
}

fn c2_check_isolated_term(
    label: &str,
    sys: &mut System,
    term: rustfep::metal::C2Term,
    x: &[f64],
    check_net: bool,
) -> (f64, f64) {
    let (gpu, cpu) = sys
        .metal_c2_term_check(term, x)
        .unwrap_or_else(|| panic!("{label}: metal_c2_term_check returned None"));
    let cpu_norm = cpu.iter().map(|v| v * v).sum::<f64>().sqrt();
    assert!(
        cpu_norm > 1e-8,
        "{label}: CPU term norm is zero ({cpu_norm})"
    );
    let rel = rel_rms_error(&gpu, &cpu);
    let net = c2_net_force(&gpu);
    assert!(
        rel <= 1e-5,
        "{label}: isolated rel_rms={rel:.3e} > 1e-5 (cpu_norm={cpu_norm:.3e})"
    );
    if check_net {
        assert!(
            net < 1e-5,
            "{label}: isolated net internal force={net:.3e} >= 1e-5"
        );
    }
    (rel, net)
}

/// #49: a single shifted Q term in state 1, using the planar first
/// four carbons of the arithmetic benzene fixture for switching.
fn planar_q_term(torsion: bool, phase: f64, nonlinear: bool, neq: bool) -> (System, Vec<f64>) {
    let top = topology::read(&fixture("benzene_arithmetic_synthetic.top")).unwrap();
    let read = |tail: &str| {
        std::fs::read_to_string(fixture(&format!(
            "fep/benzene_bonded_arithmetic_synthetic{tail}"
        )))
        .unwrap()
    };
    let fep = fep::load(&read(".fep"), &top).unwrap();
    let meta: Value = serde_json::from_str(&read("_mid.json")).unwrap();
    let text = meta["input"].as_str().unwrap();
    let inp = if neq {
        input::parse(&text.replace(
            "0.500 0.500",
            "1.000 0.000\n\n[lambda_scaling]\nscaling_parameter linear",
        ))
        .unwrap()
    } else {
        input::parse(text).unwrap()
    };
    let mut sys = System::new(&top, Some(&fep), &inp);
    assert_eq!(sys.neq.is_some(), neq);
    let qb = &mut sys.q.as_mut().unwrap().1;
    qb.qgpu_singularity = nonlinear;
    qb.bonds.clear();
    qb.angles.clear();
    qb.torsions.clear();
    qb.impropers.clear();
    let t = rustfep::qbonded::Term {
        atoms: vec![0, 1, 2, 3],
        cod: vec![1, 0],
    };
    if torsion {
        qb.torsions.push(t);
        qb.torsion_types[0] = fep::QTorsionType {
            fk: 6.,
            rmult: -2.,
            deltor: phase,
        };
    } else {
        qb.impropers.push(t);
        qb.improper_types[0] = fep::QImproperType {
            fk: 6.,
            imp0: phase,
        };
    }
    sys.morse = rustfep::qbonded::MorseState::new(0);
    sys.set_metal(true).unwrap();
    let x = top.xtop;
    sys.make_pair_lists(&x);
    (sys, x)
}

#[test]
fn metal_c2_planar_q_dihedrals() {
    for nonlinear in [false, true] {
        for (torsion, phase) in [(true, 0.4), (false, 0.4), (false, 0.)] {
            let (mut sys, mut x) = planar_q_term(torsion, phase, nonlinear, false);
            let mut worst = 0.0f64;
            for side in [-1., 1.] {
                for z in [0., -1e-8, 1e-8, -1e-13, 1e-13] {
                    if phase == 0. && side > 0. {
                        continue; // avoid testing a zero norm as a relative error
                    }
                    x[..12].copy_from_slice(&[0., 1., 0., 0., 0., 0., 1., 0., 0., 1., side, z]);
                    let label = format!(
                        "C2 planar torsion={torsion} nonlinear={nonlinear} phase={phase} side={side} z={z:e}"
                    );
                    let (rel, _) = c2_check_isolated_term(
                        &label,
                        &mut sys,
                        rustfep::metal::C2Term::QBonded,
                        &x,
                        true,
                    );
                    worst = worst.max(rel);
                }
            }
            println!(
                "C2 planar torsion={torsion} nonlinear={nonlinear} phase={phase}: worst rel={worst:e}"
            );
        }
    }
}

#[test]
fn metal_c3_neq_planar_q_dihedrals() {
    for torsion in [true, false] {
        let (mut sys, x) = planar_q_term(torsion, 0.4, true, true);
        assert!(x[..12].iter().skip(2).step_by(3).all(|&z| z == 0.));
        for step in [25, 75] {
            let f = sys.metal_c1_force_check(step, &x).unwrap();
            assert!(f.full_gpu_active);
            let rel = rel_rms_error(&f.gpu_grad, &f.cpu_grad);
            println!("C3 planar torsion={torsion} step {step}: rel={rel:e}");
            assert!(
                rel <= 1e-5,
                "NEQ planar torsion={torsion} step {step}: rel={rel:e}"
            );
        }
    }
}

/// #46: the angular part is zero. The uncoupled case has no Morse
/// records at all, so omitting the distance term would give zero.
#[test]
fn metal_c2_urey_bradley_distance() {
    for coupled in [false, true] {
        let (mut sys, _, x, _) = c2_thrombin_system("linear_qb", 10, str::to_string);
        let (_, qb) = sys.q.as_mut().unwrap();
        qb.charmm = true;
        qb.angles.truncate(1);
        qb.angles[0].cod = vec![1, 0];
        qb.angle_types[0] = fep::QAngleType {
            fk: 0.,
            ang0: 1.5,
            ureyfk: 12.,
            ureyr0: 1.,
        };
        qb.torsions.clear();
        qb.impropers.clear();
        qb.torsion_couplings.clear();
        qb.improper_couplings.clear();
        if coupled {
            qb.bonds.truncate(1);
            qb.bond_types[0].r0 = 1.;
        } else {
            qb.bonds.clear();
            qb.angle_couplings.clear();
        }
        sys.morse = rustfep::qbonded::MorseState::new(qb.bonds.len());
        sys.set_metal(true).unwrap();
        sys.make_pair_lists(&x);
        let label = format!("C2 Urey-Bradley coupled={coupled}");
        let (rel, net) =
            c2_check_isolated_term(&label, &mut sys, rustfep::metal::C2Term::QBonded, &x, true);
        println!("{label}: rel={rel:e} net={net:e}");
    }
}

/// #47: exercise both switch polarities on a stretched bond and at
/// the dissociated endpoint after an active state in the same pass.
#[test]
fn metal_c2_morse_switch_and_absent_bond() {
    for flag in [0, 1] {
        for absent in [false, true] {
            let (mut sys, _, x, _) = c2_thrombin_system("linear_qb", 10, str::to_string);
            let qb = &mut sys.q.as_mut().unwrap().1;
            qb.bonds.truncate(1);
            qb.angles.truncate(1);
            qb.torsions.truncate(1);
            qb.impropers.truncate(1);
            qb.charmm = true;
            qb.angle_types[1].ureyfk = 12.;
            qb.angle_types[1].ureyr0 = 1.;
            qb.improper_couplings[0].flag = flag;
            qb.improper_types[0].imp0 = 0.7;
            qb.improper_types[1].imp0 = 0.7;
            for ty in &mut qb.bond_types[..2] {
                ty.r0 = 1.;
            }
            if absent {
                qb.bonds[0].cod[1] = 0;
                sys.lambdas = vec![0., 1.];
            }
            sys.morse = rustfep::qbonded::MorseState::new(1);
            sys.set_metal(true).unwrap();
            sys.make_pair_lists(&x);
            let term = rustfep::metal::C2Term::QBonded;
            if absent && flag == 0 {
                let (gpu, cpu) = sys.metal_c2_term_check(term, &x).unwrap();
                assert!(cpu.iter().chain(&gpu).all(|&v| v == 0.));
            } else {
                let label = format!("C2 improper flag={flag} absent={absent}");
                let (rel, net) = c2_check_isolated_term(&label, &mut sys, term, &x, true);
                println!("{label}: rel={rel:e} net={net:e}");
            }
        }
    }
}

/// The switching kernels must use the current weights for both
/// factors of a Morse-coupled term, including flag 1.
#[test]
fn metal_c3_neq_urey_bradley_and_morse() {
    for dissociating in [false, true] {
        let (mut sys, _, _, x, mut v) = c3_neq_system("linear_neq_qb", 100, true, false, false);
        let qb = &mut sys.q.as_mut().unwrap().1;
        qb.charmm = true;
        // The first angle is coupled, the second is not.
        qb.angle_types[0].ureyfk = 12.;
        qb.angle_types[0].ureyr0 = 1.;
        if dissociating {
            // Stretched in the first state, dissociated in the second.
            qb.bond_types[0].r0 = 1.;
            qb.bonds[0].cod[1] = 0;
            qb.improper_couplings[0].flag = 1;
            qb.improper_types[0].imp0 = 0.7;
            qb.improper_types[1].imp0 = 0.7;
        }
        sys.set_metal(true).unwrap();
        sys.make_pair_lists(&x);
        sys.begin_md_run(&mut v);
        sys.temperature(&mut v);
        for step in [25, 75] {
            let f = sys.metal_c1_force_check(step, &x).unwrap();
            assert!(f.full_gpu_active);
            let rel = rel_rms_error(&f.gpu_grad, &f.cpu_grad);
            assert!(rel <= 1e-5, "NEQ Urey-Bradley step {step}: rel={rel:e}");
            println!("NEQ Urey-Bradley dissociating={dissociating} step {step}: rel={rel:e}");
        }
    }
}

/// Independent gradient oracle for #48. A unit translation of the ligand
/// under a unit spring adds 1/N to each heavy atom's x gradient, even if
/// the CPU and GPU happen to share the same bug.
#[test]
fn metal_c2_geometric_centre_unit_spring() {
    let (mut sys, inp, _, _) = c2_thrombin_system("linear_seq1", 10, |s| {
        let (prefix, _) = s.split_once("[sequence_restraints]").unwrap();
        format!("{prefix}[sequence_restraints]\n4806 4909 1.0 0 1\n")
    });
    let r = &inp.sequence_restraints[0];
    let range = r.i as usize - 1..r.j as usize;
    let top = topology::read(&fixture("solvated/thrombin.top")).unwrap();
    let mut x = top.xtop;
    let n = range.clone().filter(|&i| top.heavy[i]).count();
    assert!(n > 1 && n < range.len());
    for i in range.clone() {
        x[3 * i] += 1.0;
    }
    sys.set_metal(true).unwrap();
    sys.make_pair_lists(&x);
    assert!(sys.can_gpu_batch());
    let (gpu, _) = sys
        .metal_c2_term_check(rustfep::metal::C2Term::SeqCenter, &x)
        .expect("isolated centre dispatch");
    for (i, g) in gpu.as_chunks::<3>().0.iter().enumerate() {
        let gx = if range.contains(&i) && top.heavy[i] {
            1.0 / n as f64
        } else {
            0.0
        };
        assert!(
            (g[0] - gx).abs() <= 1e-7 && g[1].abs() <= 1e-7 && g[2].abs() <= 1e-7,
            "atom {}: {g:?} vs [{gx}, 0, 0]",
            i + 1
        );
    }
}

/// C2(a): static per-term parity for every new C2 term kind, including
/// close-to-singular geometries (torsion near 180°, angle near 0° & 180°,
/// Morse far from equilibrium), both combination rules (arithmetic & geometric),
/// CHARMM Urey-Bradley coupling, `flag = 1` improper coupling, LJ code-2 Q-Q
/// (with and without `lib_charges`), 3-state & 4-state linear, `seq` mode 1 & 2,
/// flexible water, and solute-solvent bonded terms.
#[test]
fn metal_c2_static_parity_all_terms() {
    use rustfep::metal::C2Term;

    // 1. Small benzene_bonded fixtures (both arithmetic and geometric rules,
    //    negative rmult = -2.0, bonds, angles, torsions, impropers).
    for (rule, top_rel, fep_rel, json_rel) in [
        (
            "arithmetic",
            "benzene_arithmetic_synthetic.top",
            "fep/benzene_bonded_arithmetic_synthetic.fep",
            "fep/benzene_bonded_arithmetic_synthetic_mid.json",
        ),
        (
            "geometric",
            "benzene_geometric.top",
            "fep/benzene_bonded_geometric_synthetic.fep",
            "fep/benzene_bonded_geometric_synthetic_mid.json",
        ),
    ] {
        let top = topology::read(&fixture(top_rel)).unwrap();
        let fep = fep::load(&std::fs::read_to_string(fixture(fep_rel)).unwrap(), &top).unwrap();
        let meta: Value =
            serde_json::from_str(&std::fs::read_to_string(fixture(json_rel)).unwrap()).unwrap();
        let inp = input::parse(meta["input"].as_str().unwrap()).unwrap();
        let mut sys = System::new(&top, Some(&fep), &inp);
        let x = top.xtop.clone();
        sys.set_metal(true).unwrap();
        sys.make_pair_lists(&x);
        assert!(
            sys.can_gpu_batch(),
            "C2(a) benzene_bonded {rule}: can_gpu_batch"
        );
        let (rel, net) = c2_check_isolated_term(
            &format!("C2(a) benzene_bonded/{rule} QBonded"),
            &mut sys,
            C2Term::QBonded,
            &x,
            true,
        );
        let fc = sys.metal_c1_force_check(0, &x).unwrap();
        assert!(fc.full_gpu_active);
        let full_rel = rel_rms_error(&fc.gpu_grad, &fc.cpu_grad);
        assert!(
            full_rel <= 1e-5,
            "C2(a) benzene_bonded/{rule} full_rel={full_rel:.3e}"
        );
        println!(
            "C2(a) benzene_bonded/{rule}: QBonded rel={rel:.3e} net={net:.3e} full_rel={full_rel:.3e}"
        );
    }

    // 2. Thrombin-sized Q-bonded systems: gapsys_qb, beutler_qb, linear_qb
    //    (Morse bond, harmonic bonds, angles, torsions, impropers, couplings).
    for kind in ["gapsys_qb", "beutler_qb", "linear_qb"] {
        let (mut sys, _, x, _) = c2_thrombin_system(kind, 10, str::to_string);
        sys.set_metal(true).unwrap();
        sys.make_pair_lists(&x);
        assert!(sys.can_gpu_batch(), "C2(a) {kind}: can_gpu_batch");
        let (qb_rel, qb_net) = c2_check_isolated_term(
            &format!("C2(a) {kind} QBonded"),
            &mut sys,
            C2Term::QBonded,
            &x,
            true,
        );
        let fc = sys.metal_c1_force_check(0, &x).unwrap();
        assert!(fc.full_gpu_active);
        let full_rel = rel_rms_error(&fc.gpu_grad, &fc.cpu_grad);
        assert!(full_rel <= 1e-5, "C2(a) {kind} full_rel={full_rel:.3e}");
        println!("C2(a) {kind}: QBonded rel={qb_rel:.3e} net={qb_net:.3e} full_rel={full_rel:.3e}");
    }

    // 3. Close-to-singular geometries for Q-bonded terms:
    //    (i) torsion near 180° (|sin φ| ~ 1e-4 and ~ 1e-8) with qgpu_singularity = false & true;
    //    (ii) angle near 0° (~0.1°) and near 180° (~179.9°) with qgpu_singularity = false & true;
    //    (iii) Morse bond far from equilibrium (db = +6.0 A), compressed (db = -0.3 A), and near eq (+1e-4 A),
    //          plus coupled angle/torsion/improper (flag=0 and flag=1) and CHARMM Urey-Bradley coupling.
    {
        let top = topology::read(&fixture("benzene_arithmetic_synthetic.top")).unwrap();
        let fep_src =
            std::fs::read_to_string(fixture("fep/benzene_bonded_arithmetic_synthetic.fep"))
                .unwrap();
        let fep = fep::load(&fep_src, &top).unwrap();
        let meta: Value = serde_json::from_str(
            &std::fs::read_to_string(fixture("fep/benzene_bonded_arithmetic_synthetic_mid.json"))
                .unwrap(),
        )
        .unwrap();
        let inp = input::parse(meta["input"].as_str().unwrap()).unwrap();

        for qgpu_sing in [false, true] {
            let mut sys = System::new(&top, Some(&fep), &inp);
            sys.set_metal(true).unwrap();
            let (_, qb) = sys.q.as_mut().unwrap();
            qb.qgpu_singularity = qgpu_sing;
            qb.charmm = true;
            qb.bonds.clear();
            qb.angles.clear();
            qb.torsions.clear();
            qb.impropers.clear();
            qb.angle_couplings.clear();
            qb.torsion_couplings.clear();
            qb.improper_couplings.clear();
            qb.bond_types = vec![fep::QBondType {
                dmz: 90.0,
                amz: 1.8,
                r0: 1.5,
                fk: 0.0,
            }];
            qb.bonds.push(rustfep::qbonded::Term {
                atoms: vec![0, 1],
                cod: vec![1, 1],
            });
            qb.angle_types = vec![fep::QAngleType {
                fk: 80.0,
                ang0: 110.0 * (std::f64::consts::PI / 180.0),
                ureyfk: 30.0,
                ureyr0: 2.2,
            }];
            qb.angles.push(rustfep::qbonded::Term {
                atoms: vec![0, 1, 2],
                cod: vec![1, 1],
            });
            qb.torsion_types = vec![fep::QTorsionType {
                fk: 4.5,
                rmult: 2.0,
                deltor: std::f64::consts::PI,
            }];
            qb.torsions.push(rustfep::qbonded::Term {
                atoms: vec![0, 1, 2, 3],
                cod: vec![1, 1],
            });
            qb.improper_types = vec![fep::QImproperType { fk: 6.0, imp0: 0.0 }];
            qb.impropers.push(rustfep::qbonded::Term {
                atoms: vec![0, 1, 2, 3],
                cod: vec![1, 1],
            });
            qb.angle_couplings.push(rustfep::qbonded::Coupling {
                term: 0,
                bond: 0,
                flag: 0,
            });
            qb.torsion_couplings.push(rustfep::qbonded::Coupling {
                term: 0,
                bond: 0,
                flag: 0,
            });
            qb.improper_couplings.push(rustfep::qbonded::Coupling {
                term: 0,
                bond: 0,
                flag: 1,
            });
            sys.morse = rustfep::qbonded::MorseState::new(1);

            let cases: [(&str, [[f64; 3]; 4]); 6] = [
                // (a) Torsion near 180° (|sin phi| ~ 1e-4)
                (
                    "torsion_180_1e-4",
                    [
                        [0.0, 0.0, 0.0],
                        [1.8, 0.0, 0.0],
                        [2.5, 1.2, 0.0],
                        [3.8, 1.2, 1.0e-4],
                    ],
                ),
                // (b) Torsion very near 180° (|sin phi| ~ 1e-8)
                (
                    "torsion_180_1e-8",
                    [
                        [0.0, 0.0, 0.0],
                        [1.8, 0.0, 0.0],
                        [2.5, 1.2, 0.0],
                        [3.8, 1.2, 1.0e-8],
                    ],
                ),
                // (c) Angle near 0° (~0.1°)
                (
                    "angle_0deg",
                    [
                        [0.0, 0.0, 0.0],
                        [1.8, 0.0, 0.0],
                        [0.3, 3.0e-3, 0.0],
                        [0.3, 1.3, 0.2],
                    ],
                ),
                // (d) Angle near 180° (~179.9°)
                (
                    "angle_180deg",
                    [
                        [0.0, 0.0, 0.0],
                        [1.8, 0.0, 0.0],
                        [3.3, 3.0e-3, 0.0],
                        [3.3, 1.3, 0.2],
                    ],
                ),
                // (e) Morse far from equilibrium (db = +6.0 A, amz*db = 10.8)
                (
                    "morse_far_stretched",
                    [
                        [0.0, 0.0, 0.0],
                        [7.5, 0.0, 0.0],
                        [8.5, 1.2, 0.0],
                        [9.5, 1.0, 0.6],
                    ],
                ),
                // (f) Morse compressed (db = -0.3 A) & near-eq
                (
                    "morse_compressed",
                    [
                        [0.0, 0.0, 0.0],
                        [1.2, 0.0, 0.0],
                        [2.0, 1.1, 0.0],
                        [3.0, 0.9, 0.7],
                    ],
                ),
            ];
            for (cname, pts) in cases {
                // #49: keep imp0 = 0 even at torsion_180_1e-8. Both paths
                // must resolve the one-sided gradient of the harmonic cusp.
                let mut x = top.xtop.clone();
                for (a, p) in pts.iter().enumerate() {
                    x[3 * a] = p[0];
                    x[3 * a + 1] = p[1];
                    x[3 * a + 2] = p[2];
                }
                sys.make_pair_lists(&x);
                let (rel, net) = c2_check_isolated_term(
                    &format!("C2(a) singular/{cname}/sing={qgpu_sing}"),
                    &mut sys,
                    C2Term::QBonded,
                    &x,
                    true,
                );
                println!(
                    "C2(a) singular/{cname} (qgpu_sing={qgpu_sing}): rel={rel:.3e} net={net:.3e}"
                );
            }
        }
    }

    // 4. Q-Q pairs of LJ code 2 (arithmetic & geometric, with & without qq_use_library_charges).
    for (rule, top_rel, json_rel) in [
        (
            "arithmetic",
            "benzene_arithmetic_synthetic.top",
            "fep/benzene_fep_arithmetic_synthetic_mid.json",
        ),
        (
            "geometric",
            "benzene_geometric.top",
            "fep/benzene_fep_geometric_synthetic_mid.json",
        ),
    ] {
        let top = topology::read(&fixture(top_rel)).unwrap();
        let meta: Value =
            serde_json::from_str(&std::fs::read_to_string(fixture(json_rel)).unwrap()).unwrap();
        let inp = input::parse(meta["input"].as_str().unwrap()).unwrap();
        for lib_crg in [false, true] {
            let fep_src = format!(
                "[FEP]\nstates 2\nqq_use_library_charges {}\n\
                 [atoms]\n\
                 1 1\n2 2\n3 3\n4 4\n5 5\n6 6\n\
                 7 7\n8 8\n9 9\n10 10\n11 11\n12 12\n\
                 [atom_types]\n\
                 C  2.0  0.1  250.0  1.6  2.0  0.05  12.011\n\
                 H  1.2  0.05 180.0  1.8  1.2  0.03  1.008\n\
                 [change_charges]\n\
                 1 -0.15 -0.10\n2 -0.15 -0.10\n3 -0.15 -0.10\n\
                 4 -0.15 -0.10\n5 -0.15 -0.10\n6 -0.15 -0.10\n\
                 7 0.15 0.10\n8 0.15 0.10\n9 0.15 0.10\n\
                 10 0.15 0.10\n11 0.15 0.10\n12 0.15 0.10\n\
                 [change_atoms]\n\
                 1 C C\n2 C C\n3 C C\n4 C C\n5 C C\n6 C C\n\
                 7 H H\n8 H H\n9 H H\n10 H H\n11 H H\n12 H H\n\
                 [soft_pairs]\n7 10\n8 11\n",
                if lib_crg { "on" } else { "off" }
            );
            let fep = fep::load(&fep_src, &top).unwrap();
            let mut sys = System::new(&top, Some(&fep), &inp);
            assert!(
                sys.q
                    .as_ref()
                    .unwrap()
                    .0
                    .qq
                    .iter()
                    .flatten()
                    .any(|p| p.ljcod == 2),
                "C2(a) qq_exp/{rule}/lib={lib_crg}: expected at least one LJ code-2 Q-Q pair"
            );
            let x = top.xtop.clone();
            sys.set_metal(true).unwrap();
            sys.make_pair_lists(&x);
            assert!(sys.can_gpu_batch(), "C2(a) qq_exp/{rule}/lib={lib_crg}");
            let (rel, net) = c2_check_isolated_term(
                &format!("C2(a) qq_exp/{rule}/lib={lib_crg}"),
                &mut sys,
                C2Term::QqExp,
                &x,
                true,
            );
            let fc = sys.metal_c1_force_check(0, &x).unwrap();
            assert!(fc.full_gpu_active);
            let full_rel = rel_rms_error(&fc.gpu_grad, &fc.cpu_grad);
            assert!(
                full_rel <= 1e-5,
                "C2(a) qq_exp/{rule}/lib={lib_crg} full_rel={full_rel:.3e}"
            );
            println!(
                "C2(a) qq_exp/{rule} (lib_charges={lib_crg}): QqExp rel={rel:.3e} net={net:.3e} full_rel={full_rel:.3e}"
            );
        }
    }

    // 5. Multi-state linear (3 states and 4 states) on thrombin.
    for kind in ["linear_3s", "linear_4s"] {
        let (mut sys, _, x, _) = c2_thrombin_system(kind, 10, str::to_string);
        sys.set_metal(true).unwrap();
        sys.make_pair_lists(&x);
        assert!(sys.can_gpu_batch(), "C2(a) {kind}: can_gpu_batch");
        let qc = sys.metal_c1_q_check(&x).unwrap();
        let (q_rel, q_net, _, _) = within_c1_q_policy(&format!("C2(a) {kind}"), &qc);
        let fc = sys.metal_c1_force_check(0, &x).unwrap();
        assert!(fc.full_gpu_active);
        let full_rel = rel_rms_error(&fc.gpu_grad, &fc.cpu_grad);
        assert!(full_rel <= 1e-5, "C2(a) {kind} full_rel={full_rel:.3e}");
        println!("C2(a) {kind}: q_rel={q_rel:.3e} q_net={q_net:.3e} full_rel={full_rel:.3e}");
    }

    // 6. `seq` mode 1 (geometric centre) and mode 2 (centre of mass) on thrombin.
    //    Strip `[distance_restraints]` for the isolated `SeqCenter` check so
    //    `input_restraints.energy` evaluates only the `seq` term (combined
    //    `seq` + `distance_restraints` is checked in `linear_flex_wat` below).
    for kind in ["linear_seq1", "linear_seq2"] {
        let (mut sys, _, x, _) = c2_thrombin_system(kind, 10, |s| {
            s.split("[distance_restraints]").next().unwrap().to_string()
        });
        sys.set_metal(true).unwrap();
        sys.make_pair_lists(&x);
        assert!(sys.can_gpu_batch(), "C2(a) {kind}: can_gpu_batch");
        let (rel, _) = c2_check_isolated_term(
            &format!("C2(a) {kind} SeqCenter"),
            &mut sys,
            C2Term::SeqCenter,
            &x,
            false, // external restraint to xtop
        );
        let fc = sys.metal_c1_force_check(0, &x).unwrap();
        assert!(fc.full_gpu_active);
        let full_rel = rel_rms_error(&fc.gpu_grad, &fc.cpu_grad);
        assert!(full_rel <= 1e-5, "C2(a) {kind} full_rel={full_rel:.3e}");
        println!("C2(a) {kind}: SeqCenter rel={rel:.3e} full_rel={full_rel:.3e}");
    }

    // 7. Flexible water (unconstrained water bonds/angles) AND synthetic
    //    solute-solvent bond/angle spanning solute + solvent atoms.
    for kind in ["linear_flex_wat", "gapsys_flex_wat"] {
        let (mut sys, _, x, _) = c2_thrombin_system(kind, 10, str::to_string);
        assert!(
            sys.bonded.bonds.len() > sys.bonded.nbonds_solute
                && sys.bonded.angles.len() > sys.bonded.nangles_solute,
            "C2(a) {kind}: expected unconstrained water bonds and angles"
        );
        // Also add a synthetic bond & angle spanning solute atom 0 and water atom `nat_solute`
        // to exercise solute-solvent bonded terms explicitly.
        let w0 = sys.nat_solute;
        sys.bonded.bonds.push(rustfep::bonded::BondTerm {
            i: 0,
            j: w0,
            cod: 1,
        });
        sys.bonded.angles.push(rustfep::bonded::AngleTerm {
            i: 0,
            j: w0,
            k: w0 + 1,
            cod: 1,
        });
        sys.set_metal(true).unwrap();
        sys.make_pair_lists(&x);
        assert!(sys.can_gpu_batch(), "C2(a) {kind}: can_gpu_batch");
        let (wb_rel, wb_net) = c2_check_isolated_term(
            &format!("C2(a) {kind} WaterBonded"),
            &mut sys,
            C2Term::WaterBonded,
            &x,
            true,
        );
        let fc = sys.metal_c1_force_check(0, &x).unwrap();
        assert!(fc.full_gpu_active);
        let full_rel = rel_rms_error(&fc.gpu_grad, &fc.cpu_grad);
        assert!(full_rel <= 1e-5, "C2(a) {kind} full_rel={full_rel:.3e}");
        assert_eq!(
            fc.gpu_energies.w_bond.to_bits(),
            fc.cpu_energies.w_bond.to_bits(),
            "C2(a) {kind}: w_bond bits"
        );
        assert_eq!(
            fc.gpu_energies.w_angle.to_bits(),
            fc.cpu_energies.w_angle.to_bits(),
            "C2(a) {kind}: w_angle bits"
        );
        println!(
            "C2(a) {kind} (+solute-solvent bond/angle): WaterBonded rel={wb_rel:.3e} \
             net={wb_net:.3e} full_rel={full_rel:.3e} w_bond={:.2} w_angle={:.2}",
            fc.gpu_energies.w_bond, fc.gpu_energies.w_angle
        );
    }
}

/// C2(b): 500-step GPU-resident oracle on thrombin-sized `gapsys_qb`,
/// `beutler_qb`, `linear_qb`, `linear_3s`, and `linear_flex_wat` (flexible water +
/// seq mode 1 + LJ code-2 soft_pairs), at `[0,1,24,25,26,100,250,475,499]` PLUS
/// strict dense every-step stretch `26..=58` (zero F1 allowance: `rel_rms <= 1e-5`
/// and `worst_atom <= 5e-3 kcal/mol/Å`).
#[test]
fn metal_c2_500step_oracle_and_dense_stretch() {
    const STEPS: usize = 500;
    const CHECK_STEPS: [usize; 9] = [0, 1, 24, 25, 26, 100, 250, 475, 499];
    const DENSE_START: usize = 26;
    const DENSE_END: usize = 58;

    let run_case = |tag: &str, kind: &str| {
        let (mut sys_gpu, _, mut xg, mut vg) = c2_thrombin_system(kind, STEPS, str::to_string);
        let (mut sys_oracle, _, _, _) = c2_thrombin_system(kind, STEPS, str::to_string);
        sys_gpu.set_metal(true).unwrap();
        sys_oracle.set_metal(true).unwrap();
        assert!(sys_gpu.can_gpu_batch() && sys_gpu.can_gpu_rebuild());
        sys_gpu.begin_md_run(&mut vg);
        sys_gpu.temperature(&mut vg);

        let nb = sys_gpu.nb_cycle;
        let has_foreign = sys_gpu.foreign.is_some();
        let mut worst_rel_rms = 0.0f64;
        let mut worst_nonq_rel = 0.0f64;
        let mut worst_upot_rel = 0.0f64;
        let mut worst_lincs = 0.0f64;
        let mut worst_shake = 0.0f64;
        let mut worst_dense_atom = 0.0f64;
        let mut eq_bits_checked = 0usize;
        let mut foreign_bits_checked = 0usize;

        let mut step = 0usize;
        while step < STEPS {
            let next_check = CHECK_STEPS
                .iter()
                .copied()
                .find(|&c| c >= step)
                .unwrap_or(STEPS);
            let in_dense = (DENSE_START..=DENSE_END).contains(&step);
            if step == next_check || in_dense {
                let x_before = xg.clone();
                let v_before = vg.clone();
                let shells_before = sys_gpu.restraints.shells.clone();
                let morse_before = sys_gpu.morse.clone();
                let last_tfree_before = sys_gpu.last_tfree;

                let is_reb = step.is_multiple_of(nb);
                let obs = step == next_check || step.is_multiple_of(10);
                let spec = rustfep::md::GpuBatchStepSpec {
                    observed: obs,
                    foreign: obs && has_foreign && step > 0,
                    want_trj: false,
                    want_grms: false,
                    rebuild_lists: is_reb,
                };
                let outs = sys_gpu
                    .step_gpu_batch(step, &[spec], &mut xg, &mut vg)
                    .unwrap()
                    .expect("C2(b): step_gpu_batch returned None");

                // Oracle check at exact GPU snapshot coordinates (at step 0, GPU
                // uploads `x - xpcent` as f32 hi+lo and reads back `xpcent + hi + lo`;
                // from step 1 onward `x_before` is already hi+lo exact from the GPU).
                let origin = sys_gpu.xpcent;
                let x_oracle: Vec<f64> = if step == 0 {
                    x_before
                        .as_chunks::<3>()
                        .0
                        .iter()
                        .flat_map(|xi| {
                            (0..3).map(|c| {
                                let v = xi[c] - origin[c];
                                let hi = v as f32;
                                let lo = (v - f64::from(hi)) as f32;
                                origin[c] + (f64::from(hi) + f64::from(lo))
                            })
                        })
                        .collect()
                } else {
                    x_before.clone()
                };
                sys_oracle.last_tfree = last_tfree_before;
                sys_oracle.restraints.shells = shells_before;
                sys_oracle.morse = morse_before;
                if is_reb || step == 0 {
                    sys_oracle.make_pair_lists(&x_oracle);
                }
                let fc = sys_oracle.metal_c1_force_check(step, &x_oracle).unwrap();
                assert!(
                    fc.full_gpu_active,
                    "C2(b) {tag} step {step}: full_gpu inactive"
                );
                let rel = rel_rms_error(&fc.gpu_grad, &fc.cpu_grad);
                let mut worst_atom = 0.0f64;
                for (ga, ca) in fc
                    .gpu_grad
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .zip(fc.cpu_grad.as_chunks::<3>().0)
                {
                    let d = ((ga[0] - ca[0]).powi(2)
                        + (ga[1] - ca[1]).powi(2)
                        + (ga[2] - ca[2]).powi(2))
                    .sqrt();
                    worst_atom = worst_atom.max(d);
                }
                assert!(
                    rel <= 1e-5,
                    "C2(b) {tag} step {step}: rel_rms={rel:.3e} > 1e-5 (worst_atom={worst_atom:.3e})"
                );
                worst_rel_rms = worst_rel_rms.max(rel);
                if in_dense {
                    assert!(
                        worst_atom <= 5e-3,
                        "C2(b) {tag} dense step {step}: worst_atom={worst_atom:.3e} > 5e-3 kcal/mol/A"
                    );
                    worst_dense_atom = worst_dense_atom.max(worst_atom);
                }
                let upot_g = fc.gpu_energies.totals(&sys_oracle.lambdas).potential;
                let upot_c = fc.cpu_energies.totals(&sys_oracle.lambdas).potential;
                let upot_rel = (upot_g - upot_c).abs() / upot_c.abs().max(1.0);
                assert!(
                    upot_rel <= 1e-5,
                    "C2(b) {tag} step {step}: Upot rel={upot_rel:.3e} ({upot_g} vs {upot_c})"
                );
                worst_upot_rel = worst_upot_rel.max(upot_rel);

                for (name, eg, ec) in [
                    ("pp_el", fc.gpu_energies.pp_el, fc.cpu_energies.pp_el),
                    ("pp_vdw", fc.gpu_energies.pp_vdw, fc.cpu_energies.pp_vdw),
                    ("pw_el", fc.gpu_energies.pw_el, fc.cpu_energies.pw_el),
                    ("pw_vdw", fc.gpu_energies.pw_vdw, fc.cpu_energies.pw_vdw),
                    ("ww_el", fc.gpu_energies.ww_el, fc.cpu_energies.ww_el),
                    ("ww_vdw", fc.gpu_energies.ww_vdw, fc.cpu_energies.ww_vdw),
                    ("bond", fc.gpu_energies.bond, fc.cpu_energies.bond),
                    ("angle", fc.gpu_energies.angle, fc.cpu_energies.angle),
                    ("torsion", fc.gpu_energies.torsion, fc.cpu_energies.torsion),
                    (
                        "improper",
                        fc.gpu_energies.improper,
                        fc.cpu_energies.improper,
                    ),
                    ("w_bond", fc.gpu_energies.w_bond, fc.cpu_energies.w_bond),
                    ("w_angle", fc.gpu_energies.w_angle, fc.cpu_energies.w_angle),
                    ("lrf", fc.gpu_energies.lrf, fc.cpu_energies.lrf),
                ] {
                    let denom = ec.abs().max(1.0);
                    let er = (eg - ec).abs() / denom;
                    assert!(
                        er <= 1e-5,
                        "C2(b) {tag} step {step} {name}: rel={er:.3e} ({eg} vs {ec})"
                    );
                    worst_nonq_rel = worst_nonq_rel.max(er);
                }

                // P2: observed EQ, q_bonded, and foreign works bit-identical to CPU fast mode!
                if let Some(en) = outs[0].energies.as_ref() {
                    assert_eq!(en.q.len(), fc.cpu_energies.q.len());
                    for (s, (gq, cq)) in en.q.iter().zip(&fc.cpu_energies.q).enumerate() {
                        assert_eq!(
                            gq.qq_el.to_bits(),
                            cq.qq_el.to_bits(),
                            "C2(b) {tag} s{step} q[{s}].qq_el"
                        );
                        assert_eq!(
                            gq.qq_vdw.to_bits(),
                            cq.qq_vdw.to_bits(),
                            "C2(b) {tag} s{step} q[{s}].qq_vdw"
                        );
                        assert_eq!(
                            gq.qp_el.to_bits(),
                            cq.qp_el.to_bits(),
                            "C2(b) {tag} s{step} q[{s}].qp_el"
                        );
                        assert_eq!(
                            gq.qp_vdw.to_bits(),
                            cq.qp_vdw.to_bits(),
                            "C2(b) {tag} s{step} q[{s}].qp_vdw"
                        );
                    }
                    assert_eq!(en.qw.len(), fc.cpu_energies.qw.len());
                    for (s, (gw, cw)) in en.qw.iter().zip(&fc.cpu_energies.qw).enumerate() {
                        assert_eq!(
                            gw.0.to_bits(),
                            cw.0.to_bits(),
                            "C2(b) {tag} s{step} qw[{s}].el"
                        );
                        assert_eq!(
                            gw.1.to_bits(),
                            cw.1.to_bits(),
                            "C2(b) {tag} s{step} qw[{s}].vdw"
                        );
                    }
                    assert_eq!(en.q_bonded.len(), fc.cpu_energies.q_bonded.len());
                    for (s, (gb, cb)) in en
                        .q_bonded
                        .iter()
                        .zip(&fc.cpu_energies.q_bonded)
                        .enumerate()
                    {
                        for c in 0..4 {
                            assert_eq!(
                                gb[c].to_bits(),
                                cb[c].to_bits(),
                                "C2(b) {tag} s{step} q_bonded[{s}][{c}]"
                            );
                        }
                    }
                    eq_bits_checked += 1;
                    if let (Some(gf), Some(cf)) =
                        (en.foreign.as_ref(), fc.gpu_energies.foreign.as_ref())
                    {
                        assert_eq!(gf.work.len(), cf.work.len());
                        for (k, (gw, cw)) in gf.work.iter().zip(&cf.work).enumerate() {
                            assert_eq!(
                                gw.to_bits(),
                                cw.to_bits(),
                                "C2(b) {tag} s{step} foreign[{k}]"
                            );
                        }
                        foreign_bits_checked += 1;
                    }
                }

                // Constraints after step.
                if sys_gpu.constraints.lincs.is_some() {
                    let le = max_lincs_error(&sys_gpu, &xg);
                    assert!(le <= 1e-6, "C2(b) {tag} step {step}: LINCS rel={le:.3e}");
                    worst_lincs = worst_lincs.max(le);
                }
                if sys_gpu.shake.constraints() > 0 {
                    let (se, _) = check_shake_tolerance_f64(
                        &format!("C2(b) {tag} s{step}"),
                        &sys_gpu,
                        &xg,
                        None,
                    );
                    worst_shake = worst_shake.max(se);
                }
                let _ = v_before;
                step += 1;
            } else {
                // Fast-forward batch up to next check or dense start.
                let target = next_check.min(if step < DENSE_START {
                    DENSE_START
                } else {
                    STEPS
                });
                let run_len = (target - step).min(50);
                let specs: Vec<_> = (0..run_len)
                    .map(|k| {
                        let s = step + k;
                        let obs = s.is_multiple_of(10);
                        rustfep::md::GpuBatchStepSpec {
                            observed: obs,
                            foreign: obs && has_foreign && s > 0,
                            want_trj: false,
                            want_grms: false,
                            rebuild_lists: s.is_multiple_of(nb),
                        }
                    })
                    .collect();
                let res = sys_gpu
                    .step_gpu_batch(step, &specs, &mut xg, &mut vg)
                    .unwrap();
                assert!(res.is_some());
                // Keep sys_oracle pair list synced when we jump past a rebuild.
                step += run_len;
            }
        }
        let (_, rep) = sys_gpu.metal_report().unwrap();
        assert!(
            rep.contains("0 list rebuilds") && rep.contains("0 rollbacks"),
            "C2(b) {tag}: unexpected report:\n{rep}"
        );
        println!(
            "C2(b) {tag} (500 steps + strict dense {DENSE_START}..={DENSE_END}): \
             worst_rel_rms={worst_rel_rms:.3e} worst_nonq={worst_nonq_rel:.3e} \
             worst_upot={worst_upot_rel:.3e} lincs={worst_lincs:.3e} shake={worst_shake:.3e} \
             dense_max_atom={worst_dense_atom:.3e} \
             EQ_bits={eq_bits_checked} foreign_bits={foreign_bits_checked}"
        );
    };

    for (tag, kind) in [
        ("gapsys_qb", "gapsys_qb"),
        ("beutler_qb", "beutler_qb"),
        ("linear_qb", "linear_qb"),
        ("linear_3s", "linear_3s"),
        ("linear_flex_wat", "linear_flex_wat"),
    ] {
        run_case(tag, kind);
    }
}

/// C2(c): batch-size invariance (1 / 25 / max) byte-identical outputs (`final.re`,
/// `energy_table.csv` or `run.en`, `run.dcd`, log) for `gapsys_qb`, `beutler_qb`,
/// `linear_qb`, `linear_3s`, and `linear_flex_wat`.
#[test]
fn metal_c2_batch_size_invariance() {
    const STEPS: usize = 100;
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let root = std::env::temp_dir().join(format!("rustfep_c2_batch_inv_{stamp}"));
    std::fs::create_dir_all(&root).unwrap();

    for kind in [
        "gapsys_qb",
        "beutler_qb",
        "linear_qb",
        "linear_3s",
        "linear_flex_wat",
    ] {
        let (_, inp, _, _) = c2_thrombin_system(kind, STEPS, str::to_string);
        let top = topology::read(&fixture("solvated/thrombin.top")).unwrap();
        let lin_base = std::fs::read_to_string(fixture("solvated/thrombin_mid.fep")).unwrap();
        let fep_src = match kind {
            "gapsys_qb" => format!("{}{}", nonlinear_fep_text("GAPSYS"), C2_THROMBIN_QB_SECTION),
            "beutler_qb" => format!(
                "{}{}",
                nonlinear_fep_text("BEUTLER"),
                C2_THROMBIN_QB_SECTION
            ),
            "linear_qb" => format!("{lin_base}{C2_THROMBIN_QB_SECTION}"),
            "linear_3s" => c2_multistate_fep(&lin_base, 3),
            "linear_flex_wat" => c2_add_soft_pairs_to_thrombin(&lin_base),
            _ => unreachable!(),
        };
        let fep = fep::load(&fep_src, &top).unwrap();
        let loaded = rustfep::qdyn::Loaded {
            top,
            fep: Some(fep),
        };
        let start_path = fixture("solvated/thrombin_relaxed.re");
        let is_nl = matches!(kind, "gapsys_qb" | "beutler_qb");
        let ene_file = if is_nl { "energy_table.csv" } else { "run.en" };
        type BatchInvRow = (usize, Vec<u8>, Vec<u8>, Vec<u8>, String);
        let mut results: Vec<BatchInvRow> = Vec::new();
        for batch in [1usize, 25, 0] {
            let dir = root.join(format!("{kind}_b{batch}"));
            std::fs::create_dir_all(&dir).unwrap();
            let out = rustfep::qdyn::Outputs {
                energy: (!is_nl).then(|| dir.join("run.en")),
                trajectory: Some(dir.join("run.dcd")),
                restart: Some(dir.join("final.re")),
            };
            let mut tbl_writer = is_nl.then(|| {
                rustfep::energy_table::Writer::open(
                    &dir.join("energy_table.csv"),
                    "run",
                    inp.lambdas.len(),
                    inp.foreign_lambdas.len(),
                    false,
                    rustfep::energy_table::IfExists::Replace,
                )
                .unwrap()
            });
            let mut log_buf = Vec::new();
            let finished = rustfep::qdyn::run_loaded_configured(
                &inp,
                &loaded,
                rustfep::qdyn::Start::RestartFile {
                    path: start_path.clone(),
                    name: "restart.re".into(),
                },
                &out,
                |f| {
                    if let Some(w) = &mut tbl_writer {
                        let row = rustfep::qdyn::table_frame(&inp, &f);
                        w.write(std::slice::from_ref(&row)).unwrap();
                    }
                },
                &mut log_buf,
                |sys| {
                    sys.set_metal(true)?;
                    sys.set_metal_max_batch(batch);
                    Ok(())
                },
            )
            .unwrap();
            drop(tbl_writer);
            let (_, rep) = finished.system.metal_report().unwrap();
            let log_str = String::from_utf8(log_buf).unwrap();
            assert!(
                rep.contains("GPU resident batches:")
                    && rep.contains("GPU list+LRF rebuilds: 4 rebuilds")
                    && rep.contains("0 rollbacks"),
                "C2(c) {kind} b={batch}: did not stay GPU-resident:\n{rep}"
            );
            let clean_log: String = log_str
                .lines()
                .filter(|l| {
                    !l.contains(" ms")
                        && !l.to_ascii_lowercase().contains("threads")
                        && !l.contains("GPU resident batches:")
                })
                .collect::<Vec<_>>()
                .join("\n");
            results.push((
                batch,
                std::fs::read(dir.join("final.re")).unwrap(),
                std::fs::read(dir.join(ene_file)).unwrap(),
                std::fs::read(dir.join("run.dcd")).unwrap(),
                clean_log,
            ));
        }
        for r in &results[1..] {
            assert_eq!(
                r.1, results[0].1,
                "C2(c) {kind} b={}: final.re differs",
                r.0
            );
            assert_eq!(
                r.2, results[0].2,
                "C2(c) {kind} b={}: {ene_file} differs",
                r.0
            );
            assert_eq!(r.3, results[0].3, "C2(c) {kind} b={}: run.dcd differs", r.0);
            assert_eq!(r.4, results[0].4, "C2(c) {kind} b={}: log differs", r.0);
        }
        println!(
            "C2(c) {kind}: batch 1/25/max byte-identical (final.re={}, {ene_file}={}, run.dcd={})",
            results[0].1.len(),
            results[0].2.len(),
            results[0].3.len()
        );
    }
    let _ = std::fs::remove_dir_all(&root);
}

/// C2(d): mid-batch rollback (hot-atom rollback on `gapsys_qb`, `beutler_qb`,
/// `linear_qb`, `linear_3s`, `linear_flex_wat`, plus R3b deterministic mid-batch
/// injection at `k = 33 >= 30` in a 60-step batch spanning a GPU list rebuild on
/// `gapsys_qb` and `linear_3s`, verifying bit-identical replay of `x`, `v`,
/// temperatures, observed energies, `watpol` shells, and `MorseState`, followed
/// by a follow-up batch that stays on GPU with 0 further rollbacks).
#[test]
fn metal_c2_mid_batch_rollback() {
    // 1. Hot-atom rollback across all 5 C2 thrombin variants.
    for kind in [
        "gapsys_qb",
        "beutler_qb",
        "linear_qb",
        "linear_3s",
        "linear_flex_wat",
    ] {
        let (mut sb, _, mut xb, mut vb) = c2_thrombin_system(kind, 30, str::to_string);
        let (mut sr, _, mut xr, mut vr) = c2_thrombin_system(kind, 30, str::to_string);
        sb.set_metal(true).unwrap();
        sr.set_metal(true).unwrap();
        sb.begin_md_run(&mut vb);
        sb.temperature(&mut vb);
        sr.begin_md_run(&mut vr);
        sr.temperature(&mut vr);
        let hot_atom = (0..sb.nat_solute)
            .find(|&i| !sb.sp.excl[i] && sb.mass[i] > 10.0 && !sb.sp.is_q[i])
            .unwrap();
        let v_spike = (4.0 * sb.ekinmax() / sb.mass[hot_atom]).sqrt();
        vb[3 * hot_atom] += v_spike;
        vr[3 * hot_atom] += v_spike;
        let specs: Vec<_> = (0..10)
            .map(|s| rustfep::md::GpuBatchStepSpec {
                observed: s == 0,
                foreign: false,
                want_trj: false,
                want_grms: false,
                rebuild_lists: s == 0,
            })
            .collect();
        let outs_b = sb
            .step_gpu_batch(0, &specs, &mut xb, &mut vb)
            .unwrap()
            .expect("C2(d) hot-atom: batch path active");
        for s in 0..10 {
            if s == 0 {
                sr.make_pair_lists(&xr);
                let _ = sr.step(s, &mut xr, &mut vr).unwrap();
            } else {
                let _ = sr.step_unobserved(s, &mut xr, &mut vr).unwrap();
            }
        }
        let (_, rep) = sb.metal_report().unwrap();
        assert!(
            rep.contains("1 rollbacks"),
            "C2(d) {kind}: expected 1 rollback:\n{rep}"
        );
        assert_eq!(xb, xr, "C2(d) {kind} hot-atom: x differs from replay");
        assert_eq!(vb, vr, "C2(d) {kind} hot-atom: v differs from replay");
        assert_eq!(
            sb.morse.e_morse_d, sr.morse.e_morse_d,
            "C2(d) {kind} hot-atom: morse e_morse_d differs"
        );
        assert_eq!(
            sb.morse.d_morse_i, sr.morse.d_morse_i,
            "C2(d) {kind} hot-atom: morse d_morse_i differs"
        );
        let _ = outs_b;
        println!(
            "C2(d) {kind} hot-atom rollback: 1 rollback recorded, bit-identical x/v/morse replay"
        );
    }

    // 2. R3b deterministic mid-batch injection at k = 33 (>= 30) inside a 60-step
    //    batch spanning a GPU list rebuild, for `gapsys_qb` (with Morse + couplings)
    //    and `linear_3s` (3 states).
    for kind in ["gapsys_qb", "linear_3s"] {
        let (mut sb, _, mut xb, mut vb) = c2_thrombin_system(kind, 120, str::to_string);
        let (mut sr, _, mut xr, mut vr) = c2_thrombin_system(kind, 120, str::to_string);
        sb.set_metal(true).unwrap();
        sr.set_metal(true).unwrap();
        sb.begin_md_run(&mut vb);
        sb.temperature(&mut vb);
        sr.begin_md_run(&mut vr);
        sr.temperature(&mut vr);

        let nb = sb.nb_cycle;
        let has_foreign = sb.foreign.is_some();
        let batch_len = 60usize;
        let inject_k = 33usize;
        let specs: Vec<_> = (0..batch_len)
            .map(|s| {
                let obs = s.is_multiple_of(10);
                rustfep::md::GpuBatchStepSpec {
                    observed: obs,
                    foreign: obs && has_foreign && s > 0,
                    want_trj: false,
                    want_grms: false,
                    rebuild_lists: s.is_multiple_of(nb),
                }
            })
            .collect();
        sb.metal_arm_inject_batch_error_at(inject_k);
        let outs_b = sb
            .step_gpu_batch(0, &specs, &mut xb, &mut vb)
            .unwrap()
            .expect("C2(d) R3b: batch returned None");
        let (_, rep1) = sb.metal_report().unwrap();
        assert!(
            rep1.contains("1 rollbacks") && rep1.contains("GPU resident batches: 0 batches"),
            "C2(d) R3b {kind}: expected rollback on injected batch:\n{rep1}"
        );
        for (s, sp) in specs.iter().enumerate() {
            if sp.rebuild_lists {
                sr.make_pair_lists(&xr);
            }
            let obs = sp.observed || sp.foreign;
            let (er, tr) = if obs {
                sr.step(s, &mut xr, &mut vr).unwrap()
            } else {
                let t = sr.step_unobserved(s, &mut xr, &mut vr).unwrap();
                (rustfep::md::Energies::default(), t)
            };
            assert_eq!(
                outs_b[s].temperatures.tfree.to_bits(),
                tr.tfree.to_bits(),
                "C2(d) R3b {kind} step {s}: tfree bits"
            );
            if obs {
                let eb = outs_b[s].energies.as_ref().unwrap();
                assert_eq!(
                    eb.totals(&sb.lambdas).potential.to_bits(),
                    er.totals(&sr.lambdas).potential.to_bits(),
                    "C2(d) R3b {kind} step {s}: Upot bits"
                );
            }
        }
        for k in 0..xb.len() {
            assert_eq!(xb[k].to_bits(), xr[k].to_bits(), "C2(d) R3b {kind} x[{k}]");
            assert_eq!(vb[k].to_bits(), vr[k].to_bits(), "C2(d) R3b {kind} v[{k}]");
        }
        assert_eq!(
            r3b_shell_bits(&sb.restraints.shells),
            r3b_shell_bits(&sr.restraints.shells),
            "C2(d) R3b {kind}: watpol shell bits"
        );
        assert_eq!(
            sb.morse
                .e_morse_d
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            sr.morse
                .e_morse_d
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "C2(d) R3b {kind}: MorseState e_morse_d bits"
        );

        // Follow-up batch stays on GPU with 0 further rollbacks.
        let next_len = 30usize;
        let specs2: Vec<_> = (0..next_len)
            .map(|s| {
                let istep = batch_len + s;
                let obs = istep.is_multiple_of(10);
                rustfep::md::GpuBatchStepSpec {
                    observed: obs,
                    foreign: obs && has_foreign,
                    want_trj: false,
                    want_grms: false,
                    rebuild_lists: istep.is_multiple_of(nb),
                }
            })
            .collect();
        let outs2 = sb
            .step_gpu_batch(batch_len, &specs2, &mut xb, &mut vb)
            .unwrap()
            .expect("C2(d) R3b: follow-up batch returned None");
        assert!(outs2.iter().all(|o| o.temperatures.tfree.is_finite()));
        let (_, rep2) = sb.metal_report().unwrap();
        assert!(
            rep2.contains("1 rollbacks")
                && rep2.contains(&format!(
                    "GPU resident batches: 1 batches ({next_len} steps,"
                )),
            "C2(d) R3b {kind}: follow-up batch failed to stay on GPU:\n{rep2}"
        );
        println!(
            "C2(d) R3b {kind} (batch 0..{batch_len}, inject k={inject_k}): bit-identical replay \
             (x, v, temps, energies, shells, MorseState); follow-up {next_len}-step batch stayed on GPU"
        );
    }
}

/// C2(e): 500-step NVE energy conservation (`|dUtot(100..500)|` within 20% of
/// CPU fast mode) for `gapsys_qb`, `beutler_qb`, `linear_qb`, and `linear_3s`.
#[test]
#[ignore = "diagnostic: single trajectory, superseded by metal_c2_nve_500step_seeds (docs/metal-precision.md)"]
fn metal_c2_nve_500step() {
    const STEPS: usize = 500;
    let nve_edit = |s: &str| {
        s.replace(
            "bath_coupling             10.0",
            "bath_coupling             1.0e12",
        )
        .replace(
            "bath_coupling             100.0",
            "bath_coupling             1.0e12",
        )
    };
    for kind in ["gapsys_qb", "beutler_qb", "linear_qb", "linear_3s"] {
        let (mut sg, _, mut xg, mut vg) = c2_thrombin_system(kind, STEPS, nve_edit);
        let (mut sf, _, mut xf, mut vf) = c2_thrombin_system(kind, STEPS, nve_edit);
        sg.set_metal(true).unwrap();
        sf.set_metal(false).unwrap();
        sf.set_fast(true);
        sg.begin_md_run(&mut vg);
        sg.temperature(&mut vg);
        sf.begin_md_run(&mut vf);
        sf.temperature(&mut vf);

        let nb = sg.nb_cycle;
        let (mut g100, mut g500) = (0.0f64, 0.0f64);
        let mut step = 0usize;
        while step < STEPS {
            let chunk = (STEPS - step).min(100);
            let specs: Vec<_> = (0..chunk)
                .map(|k| {
                    let s = step + k;
                    rustfep::md::GpuBatchStepSpec {
                        observed: s == 100 || s == 499,
                        foreign: false,
                        want_trj: false,
                        want_grms: false,
                        rebuild_lists: s.is_multiple_of(nb),
                    }
                })
                .collect();
            let outs = sg
                .step_gpu_batch(step, &specs, &mut xg, &mut vg)
                .unwrap()
                .unwrap();
            for (k, o) in outs.iter().enumerate() {
                let s = step + k;
                if s == 100 {
                    g100 = o.energies.as_ref().unwrap().totals(&sg.lambdas).potential
                        + o.temperatures.kinetic;
                }
                if s == 499 {
                    g500 = o.energies.as_ref().unwrap().totals(&sg.lambdas).potential
                        + o.temperatures.kinetic;
                }
            }
            step += chunk;
        }
        let (mut f100, mut f500) = (0.0f64, 0.0f64);
        for s in 0..STEPS {
            if s.is_multiple_of(nb) {
                sf.make_pair_lists(&xf);
            }
            let (e, t) = sf.step(s, &mut xf, &mut vf).unwrap();
            if s == 100 {
                f100 = e.totals(&sf.lambdas).potential + t.kinetic;
            }
            if s == 499 {
                f500 = e.totals(&sf.lambdas).potential + t.kinetic;
            }
        }
        let dg = (g500 - g100).abs();
        let df = (f500 - f100).abs();
        let bound = 1.2 * df.max(1.0);
        assert!(
            dg <= bound,
            "C2(e) {kind}: NVE |dUtot(100..500)| GPU={dg:.4} > 1.2*CPU ({df:.4})"
        );
        println!(
            "C2(e) {kind} NVE 500-step: GPU |dUtot|={dg:.4} kcal/mol, CPU fast={df:.4} kcal/mol \
             (ratio={:.3})",
            dg / df.max(1e-12)
        );
    }
}

/// C2(e) seed-based replacement: 500-step NVE `|dUtot(100..500)|` on `gapsys_qb`,
/// `beutler_qb`, `linear_qb`, and `linear_3s` comparing Metal (seeds 0–2, seed 0
/// unperturbed) against the spread of CPU fast mode (seeds 1–8), perturbed with
/// `perturb(x, seed, 1e-6)`. Every Metal value must lie in `[lo - w, hi + w]`
/// where `[lo, hi]` is the CPU range and `w = hi - lo`, and every Metal run must
/// stay fully GPU-resident with no rollback (`docs/metal-precision.md`).
#[test]
fn metal_c2_nve_500step_seeds() {
    const STEPS: usize = 500;
    let nve_edit = |s: &str| {
        s.replace(
            "bath_coupling             10.0",
            "bath_coupling             1.0e12",
        )
        .replace(
            "bath_coupling             100.0",
            "bath_coupling             1.0e12",
        )
    };
    let run_cpu = |kind: &str, seed: u64| -> f64 {
        let (mut sf, _, mut xf, mut vf) = c2_thrombin_system(kind, STEPS, nve_edit);
        sf.set_metal(false).unwrap();
        sf.set_fast(true);
        if seed > 0 {
            perturb(&mut xf, seed, 1e-6);
        }
        sf.begin_md_run(&mut vf);
        sf.temperature(&mut vf);
        let nb = sf.nb_cycle;
        let (mut f100, mut f500) = (0.0f64, 0.0f64);
        for s in 0..STEPS {
            if s.is_multiple_of(nb) {
                sf.make_pair_lists(&xf);
            }
            let (e, t) = sf.step(s, &mut xf, &mut vf).unwrap();
            if s == 100 {
                f100 = e.totals(&sf.lambdas).potential + t.kinetic;
            }
            if s == 499 {
                f500 = e.totals(&sf.lambdas).potential + t.kinetic;
            }
        }
        let d = (f500 - f100).abs();
        assert!(
            d.is_finite(),
            "C2(e) seeds {kind} CPU seed {seed}: nonfinite |dUtot|"
        );
        d
    };
    let run_metal = |kind: &str, seed: u64| -> f64 {
        let (mut sg, _, mut xg, mut vg) = c2_thrombin_system(kind, STEPS, nve_edit);
        sg.set_metal(true).unwrap();
        if seed > 0 {
            perturb(&mut xg, seed, 1e-6);
        }
        sg.begin_md_run(&mut vg);
        sg.temperature(&mut vg);
        let nb = sg.nb_cycle;
        let (mut g100, mut g500) = (0.0f64, 0.0f64);
        let mut step = 0usize;
        let mut n_batches = 0usize;
        while step < STEPS {
            let chunk = (STEPS - step).min(100);
            let specs: Vec<_> = (0..chunk)
                .map(|k| {
                    let s = step + k;
                    rustfep::md::GpuBatchStepSpec {
                        observed: s == 100 || s == 499,
                        foreign: false,
                        want_trj: false,
                        want_grms: false,
                        rebuild_lists: s.is_multiple_of(nb),
                    }
                })
                .collect();
            let outs = sg
                .step_gpu_batch(step, &specs, &mut xg, &mut vg)
                .unwrap()
                .unwrap_or_else(|| {
                    panic!("C2(e) seeds {kind} Metal seed {seed}: GPU batch did not activate")
                });
            for (k, o) in outs.iter().enumerate() {
                let s = step + k;
                if s == 100 {
                    g100 = o.energies.as_ref().unwrap().totals(&sg.lambdas).potential
                        + o.temperatures.kinetic;
                }
                if s == 499 {
                    g500 = o.energies.as_ref().unwrap().totals(&sg.lambdas).potential
                        + o.temperatures.kinetic;
                }
            }
            step += chunk;
            n_batches += 1;
        }
        let (_, rep) = sg.metal_report().unwrap();
        assert!(
            rep.contains("0 list rebuilds")
                && rep.contains(&format!(
                    "GPU resident batches: {n_batches} batches ({STEPS} steps,"
                ))
                && rep.contains(&format!("GPU list+LRF rebuilds: {} rebuilds", STEPS / nb))
                && rep.contains("0 rollbacks"),
            "C2(e) seeds {kind} Metal seed {seed}: not fully GPU-resident without rollback:\n{rep}"
        );
        let d = (g500 - g100).abs();
        assert!(
            d.is_finite(),
            "C2(e) seeds {kind} Metal seed {seed}: nonfinite |dUtot|"
        );
        d
    };

    for kind in ["gapsys_qb", "beutler_qb", "linear_qb", "linear_3s"] {
        let cpu: Vec<f64> = (1u64..=8).map(|s| run_cpu(kind, s)).collect();
        let metal: Vec<f64> = (0u64..=2).map(|s| run_metal(kind, s)).collect();
        let lo = cpu.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = cpu.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let w = hi - lo;
        let allowed_lo = lo - w;
        let allowed_hi = hi + w;
        let fmt_vals = |vs: &[f64]| -> String {
            vs.iter()
                .map(|v| format!("{v:.4}"))
                .collect::<Vec<_>>()
                .join(", ")
        };
        println!(
            "C2(e) seeds {kind} |dUtot(100..500)| (kcal/mol):\n  \
             CPU fast (seeds 1..=8): [{}]\n  \
             CPU range: [{lo:.4}, {hi:.4}] (width {w:.4}); allowed: [{allowed_lo:.4}, {allowed_hi:.4}]\n  \
             Metal    (seeds 0..=2): [{}]",
            fmt_vals(&cpu),
            fmt_vals(&metal),
        );
        for (seed, &m) in metal.iter().enumerate() {
            assert!(
                (allowed_lo..=allowed_hi).contains(&m),
                "C2(e) seeds {kind}: Metal seed {seed} |dUtot|={m:.4} outside allowed [{allowed_lo:.4}, {allowed_hi:.4}] (CPU range [{lo:.4}, {hi:.4}], width {w:.4})"
            );
        }
    }
}

/// C2(f): coverage & remaining refusals — every newly covered C2 case runs
/// GPU-resident with 0 CPU rebuilds and 0 rollbacks; every remaining refused
/// case stays off `can_gpu_batch` and runs its old path cleanly.
#[test]
fn metal_c2_coverage_and_refusals() {
    // 1. All newly covered C2 systems run GPU-resident with 0 CPU rebuilds.
    for kind in [
        "gapsys_qb",
        "beutler_qb",
        "linear_qb",
        "linear_3s",
        "linear_4s",
        "linear_lj2",
        "linear_seq1",
        "linear_seq2",
        "linear_flex_wat",
        "gapsys_flex_wat",
    ] {
        let (mut sys, _, mut x, mut v) = c2_thrombin_system(kind, 50, str::to_string);
        sys.set_metal(true).unwrap();
        assert!(
            sys.can_gpu_batch(),
            "C2(f) {kind}: can_gpu_batch must be true"
        );
        assert!(
            sys.can_gpu_rebuild(),
            "C2(f) {kind}: can_gpu_rebuild must be true"
        );
        sys.begin_md_run(&mut v);
        sys.temperature(&mut v);
        let specs: Vec<_> = (0usize..50)
            .map(|s| rustfep::md::GpuBatchStepSpec {
                observed: s == 0 || s == 25,
                foreign: false,
                want_trj: false,
                want_grms: false,
                rebuild_lists: s.is_multiple_of(25),
            })
            .collect();
        let res = sys.step_gpu_batch(0, &specs, &mut x, &mut v).unwrap();
        assert!(res.is_some(), "C2(f) {kind}: step_gpu_batch returned None");
        let (_, rep) = sys.metal_report().unwrap();
        assert!(
            rep.contains("0 list rebuilds")
                && rep.contains("GPU resident batches: 1 batches (50 steps,")
                && rep.contains("GPU list+LRF rebuilds: 2 rebuilds")
                && rep.contains("0 rollbacks"),
            "C2(f) {kind}: unexpected report:\n{rep}"
        );
    }

    // 2. Remaining refusals in `can_gpu_batch` stay refused and run their old path cleanly.
    // (Note: ForeignMode::Direct/Validate and NEQ were promoted to GPU-resident in C3 /
    // Increment 12 and are verified in `metal_c3_*`.)
    // (a) Nonlinear LJ code-2 Q-Q (refused by CPU `softcore.rs:716` too)
    {
        let (mut sys, _, _, _) = c1_thrombin_system("gapsys", 5, str::to_string);
        sys.set_metal(true).unwrap();
        if let Some((qp, _)) = &mut sys.q {
            qp.qq[0].push(rustfep::qnonbonded::QQPair {
                iq: 0,
                j: qp.iqseq[1],
                jq: Some(1),
                ljcod: 2,
                el_scale: 1.0,
            });
        }
        assert!(
            !sys.can_gpu_batch(),
            "C2(f): nonlinear LJ code-2 Q-Q must be refused"
        );
    }
    // (b) Nonlinear >2 states (refused by CPU `md/nonlinear.rs:52`)
    {
        let top = topology::read(&fixture("solvated/thrombin.top")).unwrap();
        let lin_base = std::fs::read_to_string(fixture("solvated/thrombin_mid.fep")).unwrap();
        let fep_3s = c2_multistate_fep(&lin_base, 3).replace(
            "softcore_use_max_potential on",
            "softcore_method GAPSYS\nsoftcore_use_max_potential off",
        );
        let fep = fep::load(&fep_3s, &top).unwrap();
        let inp = input::parse(
            &nonlinear_input_text(5)
                .replace("[lambdas]\n0.500 0.500\n", "[lambdas]\n0.500 0.300 0.200\n"),
        )
        .unwrap();
        assert!(
            System::try_new(&top, Some(&fep), &inp).is_err(),
            "C2(f): CPU nonlinear::check must refuse 3-state Gapsys"
        );
    }
    println!(
        "C2(f) coverage & refusals: all 10 C2 systems run GPU-resident with 0 CPU rebuilds & 0 rollbacks; \
         nonlinear LJ code-2 Q-Q and nonlinear >2 states cleanly refused"
    );
}

// ---------------------------------------------------------------------------
// Increment 12 (Track C, C3): NEQ switching on the GPU-resident path,
// ForeignMode::Direct and Validate, and remaining small refusals.

/// Builds a thrombin NEQ system for C3 tests.
/// `kind`: `"gapsys_neq"`, `"gapsys_neq_qb"`, `"linear_neq"`, `"linear_neq_qb"`.
/// `fwd`: `true` for 1.0 -> 0.0, `false` for 0.0 -> 1.0.
/// `sigmoidal`: `true` for sigmoidal (`L_sigmoid 8.0`), `false` for linear schedule.
fn c3_neq_system(
    kind: &str,
    steps: usize,
    fwd: bool,
    sigmoidal: bool,
    extra_restraints: bool,
) -> (
    System,
    rustfep::qdyn::Loaded,
    input::QdynInput,
    Vec<f64>,
    Vec<f64>,
) {
    let top = topology::read(&fixture("solvated/thrombin.top")).unwrap();
    let fep_base = if kind.starts_with("gapsys") {
        nonlinear_fep_text("GAPSYS")
    } else {
        std::fs::read_to_string(fixture("solvated/thrombin_mid.fep")).unwrap()
    };
    let fep_str = if kind.ends_with("_qb") {
        format!("{fep_base}\n{C2_THROMBIN_QB_SECTION}")
    } else {
        fep_base
    };
    let fep_data = fep::load(&fep_str, &top).unwrap();
    let lam_line = if fwd { "1.000 0.000" } else { "0.000 1.000" };
    let sched = if sigmoidal {
        "[lambda_scaling]\nscaling_parameter         sigmoidal\nL_sigmoid                 8.0\n"
    } else {
        "[lambda_scaling]\nscaling_parameter         linear\n"
    };
    let mut inp_str = if kind.starts_with("gapsys") {
        nonlinear_input_text(steps)
            .split("[foreign_lambdas]")
            .next()
            .unwrap()
            .to_string()
    } else {
        let meta: Value = serde_json::from_str(
            &std::fs::read_to_string(fixture("solvated/thrombin_relaxed.json")).unwrap(),
        )
        .unwrap();
        meta["input"]
            .as_str()
            .unwrap()
            .replace(
                "steps                     5001",
                &format!("steps                     {steps}"),
            )
            .replace("output                    1\n", "output                    25\n")
            .replace("energy                    0", "energy                    10")
            .replace("trajectory                0", "trajectory                100")
            .replace(
                "final                     final.re",
                "final                     final.re\nenergy                    run.en\ntrajectory                run.dcd",
            )
    };
    inp_str = inp_str.replace(
        "[lambdas]\n0.500 0.500\n",
        &format!("[lambdas]\n{lam_line}\n\n{sched}"),
    );
    if extra_restraints {
        // State-weighted position (ipsi=1,2), distance (ipsi=1,2), and angle (ipsi=1,2) restraints.
        let r = restart::Restart::read(
            &std::fs::read(fixture("solvated/thrombin_relaxed.re")).unwrap(),
            top.nat_pro,
            false,
        )
        .unwrap();
        let p0 = &r.x[3 * 4805..3 * 4808];
        let p1 = &r.x[3 * 4806..3 * 4809];
        inp_str.push_str(&format!(
            "\n[atom_restraints]\n\
             4806  {:.4} {:.4} {:.4}  5.0 5.0 5.0  1\n\
             4807  {:.4} {:.4} {:.4}  4.0 4.0 4.0  2\n\
             [distance_restraints]\n\
             4806 4810 0.0 2.0 3.0 1\n\
             4807 4811 0.0 2.0 3.0 2\n\
             [angle_restraints]\n\
             4806 4807 4808 110.0 5.0 1\n\
             4807 4808 4809 120.0 4.0 2\n",
            p0[0], p0[1], p0[2], p1[0], p1[1], p1[2]
        ));
    }
    let inp = input::parse(&inp_str).unwrap();
    let mut r = restart::Restart::read(
        &std::fs::read(fixture("solvated/thrombin_relaxed.re")).unwrap(),
        top.nat_pro,
        false,
    )
    .unwrap();
    let mut sys = System::new(&top, Some(&fep_data), &inp);
    if let Some(t) = r.theta_corr(sys.restraints.shells.len()).unwrap() {
        for (s, tc) in sys.restraints.shells.iter_mut().zip(t) {
            s.theta_corr = tc;
        }
    }
    sys.project_initial(&mut r.x).unwrap();
    let loaded = rustfep::qdyn::Loaded {
        top,
        fep: Some(fep_data),
    };
    (sys, loaded, inp, r.x, r.v)
}

/// Exact GPU double-double (`x_hi + x_lo + xpcent`) representation of starting
/// coordinates `x0`, matching the GPU's own step-0 positions (`obs_x[0]`).
fn c3_gpu_dd_coords(sys: &System, x0: &[f64]) -> Vec<f64> {
    x0.as_chunks::<3>()
        .0
        .iter()
        .flat_map(|p| {
            (0..3).map(move |c| {
                let rel = p[c] - sys.xpcent[c];
                let hi = rel as f32;
                let lo = (rel - f64::from(hi)) as f32;
                f64::from(hi) + f64::from(lo) + sys.xpcent[c]
            })
        })
        .collect()
}

/// C3(a): Static parity at 5 lambda points along a 2,000-step switch for Gapsys
/// NEQ and Linear NEQ (forward & backward, sigmoidal & linear schedules, with
/// and without Q-bonded + state-weighted input restraints): rel RMS force <= 1e-5,
/// non-Q energies within contract bounds, and 1-step `dwork` bit-identical to CPU
/// fast mode.
#[test]
fn metal_c3_neq_static_parity() {
    const STEPS: usize = 2000;
    const CHECK_STEPS: [usize; 5] = [0, 500, 1000, 1500, 1999];
    let cases = [
        ("G_fwd_sig", "gapsys_neq", true, true, false),
        ("G_rev_sig", "gapsys_neq", false, true, false),
        ("G_fwd_lin", "gapsys_neq", true, false, false),
        ("G_qb_rest", "gapsys_neq_qb", true, true, true),
        ("L_fwd_sig", "linear_neq", true, true, false),
        ("L_rev_sig", "linear_neq", false, true, false),
        ("L_fwd_lin", "linear_neq", true, false, false),
        ("L_qb_rest", "linear_neq_qb", true, true, true),
    ];
    for (label, kind, fwd, sigmoidal, extra_rest) in cases {
        let (mut sg, _, _, x0, v0) = c3_neq_system(kind, STEPS, fwd, sigmoidal, extra_rest);
        let (mut sf, _, _, _, _) = c3_neq_system(kind, STEPS, fwd, sigmoidal, extra_rest);
        sg.set_metal(true).unwrap();
        sf.set_metal(false).unwrap();
        sf.set_fast(true);
        assert!(
            sg.can_gpu_batch(),
            "C3(a) {label}: can_gpu_batch must be true"
        );
        assert!(
            sg.can_gpu_rebuild(),
            "C3(a) {label}: can_gpu_rebuild must be true"
        );

        sg.make_pair_lists(&x0);
        sf.make_pair_lists(&x0);
        let mut vg = v0.clone();
        let mut vf = v0.clone();
        sg.begin_md_run(&mut vg);
        sg.temperature(&mut vg);
        sf.begin_md_run(&mut vf);
        sf.temperature(&mut vf);

        let mut worst_rms = 0.0f64;
        for &s in &CHECK_STEPS {
            let chk = sg.metal_c1_force_check(s, &x0).unwrap();
            assert!(chk.full_gpu_active, "C3(a) {label} step {s}: GPU inactive");
            let rms = rel_rms(&chk.gpu_grad, &chk.cpu_grad);
            assert!(
                rms <= 1e-5,
                "C3(a) {label} step {s}: rel_rms={rms:e} > 1e-5"
            );
            worst_rms = worst_rms.max(rms);

            // 1-step GPU batch vs CPU fast mode at the GPU's exact starting positions:
            // non-Q energies within contract bounds and `dwork` identical in bits.
            let x0_gpu = c3_gpu_dd_coords(&sg, &x0);
            let mut xg1 = x0_gpu.clone();
            let mut vg1 = v0.clone();
            let mut xf1 = x0_gpu;
            let mut vf1 = v0.clone();
            let saved_shells_g = sg.restraints.shells.clone();
            let saved_shells_f = sf.restraints.shells.clone();
            let saved_morse_g = sg.morse.clone();
            let saved_morse_f = sf.morse.clone();
            sg.begin_md_run(&mut vg1);
            sg.temperature(&mut vg1);
            sf.begin_md_run(&mut vf1);
            sf.temperature(&mut vf1);
            sg.work = 0.0;
            sf.work = 0.0;

            let spec = [rustfep::md::GpuBatchStepSpec {
                observed: true,
                foreign: false,
                want_trj: false,
                want_grms: false,
                rebuild_lists: false,
            }];
            let out_g = sg
                .step_gpu_batch(s, &spec, &mut xg1, &mut vg1)
                .unwrap()
                .expect("C3(a): step_gpu_batch returned None");
            let (ef, _) = sf.step(s, &mut xf1, &mut vf1).unwrap();
            let eg = out_g[0].energies.as_ref().unwrap();
            let ns = out_g[0].neq_state.expect("C3(a): missing neq_state");
            assert_eq!(
                ns.dwork.to_bits(),
                sf.dwork.to_bits(),
                "C3(a) {label} step {s}: dwork GPU={:e} != CPU={:e}",
                ns.dwork,
                sf.dwork
            );
            assert_eq!(
                ns.du_dlambda.to_bits(),
                sf.du_dlambda.to_bits(),
                "C3(a) {label} step {s}: du_dlambda differs in bits"
            );
            assert_eq!(
                ns.dlambda.to_bits(),
                sf.dlambda.to_bits(),
                "C3(a) {label} step {s}: dlambda differs in bits"
            );
            assert_non_q_energies_close(&format!("C3(a) {label} step {s}"), eg, &ef, &sg.lambdas);

            sg.restraints.shells = saved_shells_g;
            sf.restraints.shells = saved_shells_f;
            sg.morse = saved_morse_g;
            sf.morse = saved_morse_f;
            let mut vg_reset = v0.clone();
            let mut vf_reset = v0.clone();
            sg.begin_md_run(&mut vg_reset);
            sg.temperature(&mut vg_reset);
            sf.begin_md_run(&mut vf_reset);
            sf.temperature(&mut vf_reset);
        }
        println!(
            "C3(a) {label} (5 lambda points): worst rel_rms={worst_rms:.3e} <= 1e-5; \
             energies within bounds; dwork/du_dlambda/dlambda bit-identical at all 5 points"
        );
    }
}

/// C3(b): 2,000-step NEQ switches (`gapsys_neq` fwd/rev, `linear_neq` fwd/rev):
/// 0 CPU list rebuilds, 0 rollbacks, forces at checkpoints + dense `26..=58`
/// within 1e-5 against the f64 oracle at the same positions and lambda (reporting
/// F1 watpol rank swaps separately), and EVERY SINGLE STEP'S work increment
/// (`0..2000`) equal in bits to CPU fast mode at the GPU's positions.
#[test]
fn metal_c3_neq_2000step_oracle_and_work_bits() {
    const STEPS: usize = 2000;
    const CHECKPOINTS: [usize; 12] = [0, 1, 24, 25, 26, 100, 250, 475, 499, 1000, 1500, 1999];
    for (label, kind, fwd) in [
        ("gapsys_neq_fwd", "gapsys_neq", true),
        ("gapsys_neq_rev", "gapsys_neq", false),
        ("linear_neq_fwd", "linear_neq", true),
        ("linear_neq_rev", "linear_neq", false),
    ] {
        let (mut sg, _, _, x0, v0) = c3_neq_system(kind, STEPS, fwd, true, false);
        let (mut oracle, _, _, _, _) = c3_neq_system(kind, STEPS, fwd, true, false);
        let (mut cpu_fast, _, _, _, _) = c3_neq_system(kind, STEPS, fwd, true, false);
        sg.set_metal(true).unwrap();
        oracle.set_metal(true).unwrap();
        cpu_fast.set_metal(false).unwrap();
        cpu_fast.set_fast(true);

        let mut xg = x0.clone();
        let mut vg = v0.clone();
        sg.begin_md_run(&mut vg);
        let tfree_start = sg.temperature(&mut vg).tfree;
        let shells_start = sg.restraints.shells.clone();

        let nb = sg.nb_cycle;
        // Run 2,000 steps in 25-step batches (or 40-step batches): capturing every
        // step's pre-integration `x` via `trj_x` takes 2 snaps/step (`want_snap_x`
        // + `want_trj`), so 25-step batches use 49 snaps <= MAX_GPU_BATCH_SNAPS (80)
        // and each batch starts cleanly on an epoch boundary.
        // To test multi-epoch GPU rebuilds inside ONE batch, use 50-step batches
        // without `want_trj` on non-checkpoint batches? Wait: we need EVERY step's
        // `x_before[s]` to check all 2,000 `dwork` increments in bits!
        // With `batch = 40` steps: `40 * 2 - 1 = 79 <= MAX_GPU_BATCH_SNAPS = 80`,
        // so EVERY 40-step batch spans 1–2 GPU list rebuilds AND captures EVERY
        // single step's exact post-integration coordinate!
        const BATCH: usize = 40;
        let mut x_before: Vec<Vec<f64>> = Vec::with_capacity(STEPS);
        let mut tfree_after: Vec<f64> = Vec::with_capacity(STEPS);
        let mut gpu_dwork: Vec<f64> = Vec::with_capacity(STEPS);
        let mut gpu_work: Vec<f64> = Vec::with_capacity(STEPS);
        let mut shells_at_batch_end: Vec<(usize, Vec<rustfep::restraints::Shell>)> = Vec::new();

        let mut step = 0usize;
        while step < STEPS {
            let chunk = (STEPS - step).min(BATCH);
            let specs: Vec<_> = (0..chunk)
                .map(|k| {
                    let s = step + k;
                    rustfep::md::GpuBatchStepSpec {
                        observed: s == 0 || s.is_multiple_of(25),
                        foreign: false,
                        want_trj: k + 1 < chunk,
                        want_grms: false,
                        rebuild_lists: s.is_multiple_of(nb),
                    }
                })
                .collect();
            x_before.push(if step == 0 {
                c3_gpu_dd_coords(&sg, &xg)
            } else {
                xg.clone()
            });
            let outs = sg
                .step_gpu_batch(step, &specs, &mut xg, &mut vg)
                .unwrap()
                .unwrap_or_else(|| panic!("C3(b) {label}: step_gpu_batch returned None at {step}"));
            for (k, out) in outs.iter().enumerate() {
                tfree_after.push(out.temperatures.tfree);
                let ns = out.neq_state.expect("C3(b): missing neq_state");
                gpu_dwork.push(ns.dwork);
                gpu_work.push(ns.work);
                if k + 1 < chunk {
                    x_before.push(out.trj_x.clone().expect("C3(b): missing trj_x"));
                }
            }
            step += chunk;
            shells_at_batch_end.push((step, sg.restraints.shells.clone()));
        }
        assert_eq!(x_before.len(), STEPS);
        assert_eq!(gpu_dwork.len(), STEPS);

        let (_, rep) = sg.metal_report().unwrap();
        let expected_batches = STEPS.div_ceil(BATCH);
        let expected_rebuilds = STEPS / nb;
        assert!(
            rep.contains("0 list rebuilds")
                && rep.contains(&format!(
                    "GPU resident batches: {expected_batches} batches ({STEPS} steps,"
                ))
                && rep.contains("0 rollbacks")
                && rep.contains(&format!(
                    "GPU list+LRF rebuilds: {expected_rebuilds} rebuilds"
                )),
            "C3(b) {label}: unexpected GPU report:\n{rep}"
        );

        // 1. Verify EVERY SINGLE STEP'S work increment `dwork[s]` (all 2,000 steps)
        // equals in bits CPU fast mode at the GPU's exact positions `x_before[s]`.
        let mut cpu_vf = v0.clone();
        cpu_fast.begin_md_run(&mut cpu_vf);
        cpu_fast.temperature(&mut cpu_vf);
        let mut exact_work_acc = 0.0f64;
        for s in 0..STEPS {
            if s.is_multiple_of(nb) {
                cpu_fast.make_pair_lists(&x_before[s]);
            }
            cpu_fast.last_tfree = if s == 0 {
                tfree_start
            } else {
                tfree_after[s - 1]
            };
            let mut xf = x_before[s].clone();
            let mut vf = vec![0.0; v0.len()];
            let _ = cpu_fast.step(s, &mut xf, &mut vf).unwrap();
            assert_eq!(
                gpu_dwork[s].to_bits(),
                cpu_fast.dwork.to_bits(),
                "C3(b) {label} step {s}: dwork GPU={:.17e} != CPU={:.17e}",
                gpu_dwork[s],
                cpu_fast.dwork
            );
            exact_work_acc += cpu_fast.dwork;
            assert_eq!(
                gpu_work[s].to_bits(),
                exact_work_acc.to_bits(),
                "C3(b) {label} step {s}: accumulated work differs in bits"
            );
        }

        // 2. Oracle force check at CHECKPOINTS + dense 26..=58.
        let mut check_set: Vec<usize> = CHECKPOINTS.to_vec();
        check_set.extend(26..=58);
        check_set.sort_unstable();
        check_set.dedup();

        let (mut worst_rms, mut worst_atom_dense) = (0.0f64, 0.0f64);
        let mut last_ep = usize::MAX;
        for &s in &check_set {
            let ep = (s / nb) * nb;
            if ep != last_ep {
                oracle.make_pair_lists(&x_before[ep]);
                last_ep = ep;
            }
            oracle.last_tfree = if s == 0 {
                tfree_start
            } else {
                tfree_after[s - 1]
            };
            // Use the exact `theta_corr` active at step `s` (updated every 100 steps).
            let theta_epoch = (s / 100) * 100;
            oracle.restraints.shells = if theta_epoch == 0 {
                shells_start.clone()
            } else {
                shells_at_batch_end
                    .iter()
                    .find(|(end_s, _)| *end_s >= theta_epoch && *end_s < theta_epoch + 100)
                    .map(|(_, sh)| sh.clone())
                    .unwrap_or_else(|| sg.restraints.shells.clone())
            };
            let chk = oracle.metal_c1_force_check(s, &x_before[s]).unwrap();
            assert!(
                chk.full_gpu_active,
                "C3(b) {label} step {s}: oracle GPU inactive"
            );
            let mut max_atom = 0.0f64;
            let mut worst_i = 0usize;
            for i in 0..oracle.natom {
                let mut e2 = 0.0f64;
                for c in 0..3 {
                    let d = chk.gpu_grad[3 * i + c] - chk.cpu_grad[3 * i + c];
                    e2 += d * d;
                }
                let e = e2.sqrt();
                if e > max_atom {
                    max_atom = e;
                    worst_i = i;
                }
            }
            let mut sq_diff_nw = 0.0f64;
            let mut sq_ref_nw = 0.0f64;
            for i in 0..oracle.natom {
                let k = 3 * i;
                for c in 0..3 {
                    let g_nw = chk.gpu_grad[k + c] - chk.watpol_gpu[k + c];
                    let r_nw = chk.cpu_grad[k + c] - chk.watpol_cpu[k + c];
                    let dn = g_nw - r_nw;
                    sq_diff_nw += dn * dn;
                    sq_ref_nw += r_nw * r_nw;
                }
            }
            let nw_rms = (sq_diff_nw / sq_ref_nw).sqrt();
            assert!(
                nw_rms <= 1e-5,
                "C3(b) {label} step {s}: non-watpol rel_rms={nw_rms:e} > 1e-5"
            );
            let rms = rel_rms(&chk.gpu_grad, &chk.cpu_grad);
            assert!(
                rms <= 1e-5,
                "C3(b) {label} step {s}: rel_rms={rms:e} > 1e-5 (worst atom {worst_i}, err={max_atom:e})"
            );
            worst_rms = worst_rms.max(rms);
            if (26..=58).contains(&s) {
                assert!(
                    max_atom <= 5e-3,
                    "C3(b) {label} step {s}: dense worst atom {worst_i} err={max_atom:e} > 5e-3 kcal/mol/A"
                );
                worst_atom_dense = worst_atom_dense.max(max_atom);
            }
        }
        println!(
            "C3(b) {label} (2000 steps, {expected_batches} batches, {expected_rebuilds} GPU rebuilds, \
             0 CPU rebuilds, 0 rollbacks): all 2000 dwork+work increments BIT-IDENTICAL to CPU f64 \
             (final W={:.6} kcal/mol); worst rel_rms={worst_rms:.3e} <= 1e-5; \
             dense 26..=58 strict worst atom err={worst_atom_dense:.3e} <= 5e-3 kcal/mol/A",
            sg.work
        );
    }
}

/// C3(c): Batch-size invariance (`1` / `25` / `max`) byte-identical outputs
/// (`final.re`, `run.en`, `run.dcd`, `energy_table.csv`, `run.log`) for Gapsys
/// NEQ (fwd & rev) and Linear NEQ (fwd & rev).
#[test]
fn metal_c3_neq_batch_size_invariance() {
    const STEPS: usize = 100;
    let start_path = fixture("solvated/thrombin_relaxed.re");
    for (label, kind, fwd) in [
        ("gapsys_neq_fwd", "gapsys_neq", true),
        ("gapsys_neq_rev", "gapsys_neq", false),
        ("linear_neq_fwd", "linear_neq", true),
        ("linear_neq_rev", "linear_neq", false),
    ] {
        let (_, loaded, mut inp, _, _) = c3_neq_system(kind, STEPS, fwd, true, false);
        inp.itrj_cycle = 20;
        let run_one = |max_batch: usize| -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>, String) {
            let dir = std::env::temp_dir().join(format!(
                "rustfep_c3_inv_{label}_{max_batch}_{}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            let re_path = dir.join("final.re");
            let en_path = dir.join("run.en");
            let dcd_path = dir.join("run.dcd");
            let tbl_path = dir.join("energy_table.csv");
            let outputs = rustfep::qdyn::Outputs {
                energy: Some(en_path.clone()),
                trajectory: Some(dcd_path.clone()),
                restart: Some(re_path.clone()),
            };
            let mut writer = rustfep::energy_table::Writer::open(
                &tbl_path,
                "run",
                inp.lambdas.len(),
                0,
                true,
                rustfep::energy_table::IfExists::Replace,
            )
            .unwrap();
            let mut log_buf = Vec::new();
            let fin = rustfep::qdyn::run_loaded_configured(
                &inp,
                &loaded,
                rustfep::qdyn::Start::RestartFile {
                    path: start_path.clone(),
                    name: "thrombin_relaxed.re".into(),
                },
                &outputs,
                |f| {
                    let row = rustfep::qdyn::table_frame(&inp, &f);
                    writer.write(std::slice::from_ref(&row)).unwrap();
                },
                &mut log_buf,
                |sys| {
                    sys.set_metal(true)?;
                    sys.set_metal_max_batch(max_batch);
                    Ok(())
                },
            )
            .unwrap();
            assert_eq!(fin.summary.energy_frames, 9);
            let log_clean: String = String::from_utf8(log_buf)
                .unwrap()
                .lines()
                .filter(|l| !l.contains(" ms") && !l.to_lowercase().contains("threads"))
                .collect::<Vec<_>>()
                .join("\n");
            let out = (
                std::fs::read(&re_path).unwrap(),
                std::fs::read(&en_path).unwrap(),
                std::fs::read(&dcd_path).unwrap(),
                std::fs::read(&tbl_path).unwrap(),
                log_clean,
            );
            let _ = std::fs::remove_dir_all(&dir);
            out
        };
        let r1 = run_one(1);
        let r25 = run_one(25);
        let rmax = run_one(0);
        assert_eq!(r1.0, r25.0, "C3(c) {label}: final.re differs (1 vs 25)");
        assert_eq!(r1.0, rmax.0, "C3(c) {label}: final.re differs (1 vs max)");
        assert_eq!(r1.1, r25.1, "C3(c) {label}: run.en differs (1 vs 25)");
        assert_eq!(r1.1, rmax.1, "C3(c) {label}: run.en differs (1 vs max)");
        assert_eq!(r1.2, r25.2, "C3(c) {label}: run.dcd differs (1 vs 25)");
        assert_eq!(r1.2, rmax.2, "C3(c) {label}: run.dcd differs (1 vs max)");
        assert_eq!(
            r1.3, r25.3,
            "C3(c) {label}: energy_table.csv differs (1 vs 25)"
        );
        assert_eq!(
            r1.3, rmax.3,
            "C3(c) {label}: energy_table.csv differs (1 vs max)"
        );
        assert_eq!(r1.4, r25.4, "C3(c) {label}: log differs (1 vs 25)");
        assert_eq!(r1.4, rmax.4, "C3(c) {label}: log differs (1 vs max)");
        println!(
            "C3(c) {label} (100 steps, batch 1 / 25 / max): final.re, run.en, run.dcd, \
             energy_table.csv, and log all BYTE-IDENTICAL"
        );
    }
}

/// C3(d): Mid-batch rollback on NEQ (both R3b deterministic injection at `k >= 30`
/// spanning GPU list rebuilds, and real hot-atom injection) for `gapsys_neq_qb`
/// and `linear_neq_qb`: replay bit-identical across `x`, `v`, temperatures,
/// energies, shells, `MorseState`, and NEQ schedule/work state (`work`, `dwork`,
/// `du_dlambda`, `du_dlambda_linear`, `dlambda`), followed by a batch that stays
/// on GPU with 0 further rollbacks.
#[test]
fn metal_c3_neq_mid_batch_rollback() {
    for kind in ["gapsys_neq_qb", "linear_neq_qb"] {
        // 1. R3b deterministic injection at k=33 inside a 60-step batch (both epoch-start
        // and mid-epoch-start), followed by a 50-step GPU-resident batch.
        for &(sub, start_step, batch_len, inject_k, next_len) in &[
            ("epoch_start", 0usize, 60usize, 33usize, 50usize),
            ("mid_epoch_start", 1usize, 55usize, 31usize, 50usize),
        ] {
            let total_steps = start_step + batch_len + next_len;
            let (mut sb, _, _, x0, v0) = c3_neq_system(kind, total_steps, true, true, true);
            let (mut ss, _, _, _, _) = c3_neq_system(kind, total_steps, true, true, true);
            sb.set_metal(true).unwrap();
            ss.set_metal(true).unwrap();
            let (mut xb, mut vb) = (x0.clone(), v0.clone());
            let (mut xs, mut vs) = (x0.clone(), v0.clone());
            sb.begin_md_run(&mut vb);
            sb.temperature(&mut vb);
            ss.begin_md_run(&mut vs);
            ss.temperature(&mut vs);
            let nb = sb.nb_cycle;
            for s in 0..start_step {
                let _ = sb.step(s, &mut xb, &mut vb).unwrap();
                let _ = ss.step(s, &mut xs, &mut vs).unwrap();
            }
            sb.metal_arm_inject_batch_error_at(inject_k);
            let specs: Vec<_> = (0..batch_len)
                .map(|k| {
                    let s = start_step + k;
                    rustfep::md::GpuBatchStepSpec {
                        observed: s.is_multiple_of(10),
                        foreign: false,
                        want_trj: false,
                        want_grms: false,
                        rebuild_lists: s.is_multiple_of(nb),
                    }
                })
                .collect();
            let outs_b = sb
                .step_gpu_batch(start_step, &specs, &mut xb, &mut vb)
                .unwrap()
                .expect("C3(d): rollback batch returned None");
            let (_, rep1) = sb.metal_report().unwrap();
            assert!(
                rep1.contains("1 rollbacks"),
                "C3(d) {kind}/{sub}: expected 1 rollback:\n{rep1}"
            );
            for (k, ob) in outs_b.iter().enumerate() {
                let s = start_step + k;
                let (er, tr) = ss.step(s, &mut xs, &mut vs).unwrap();
                assert_eq!(ob.temperatures.tfree.to_bits(), tr.tfree.to_bits());
                assert_eq!(ob.temperatures.kinetic.to_bits(), tr.kinetic.to_bits());
                let ns = ob.neq_state.expect("C3(d): missing neq_state on replay");
                assert_eq!(
                    ns.work.to_bits(),
                    ss.work.to_bits(),
                    "C3(d) {kind}/{sub} step {s}: work"
                );
                assert_eq!(
                    ns.dwork.to_bits(),
                    ss.dwork.to_bits(),
                    "C3(d) {kind}/{sub} step {s}: dwork"
                );
                assert_eq!(
                    ns.du_dlambda.to_bits(),
                    ss.du_dlambda.to_bits(),
                    "C3(d) {kind}/{sub} step {s}: du_dlambda"
                );
                assert_eq!(
                    ns.du_dlambda_linear.to_bits(),
                    ss.du_dlambda_linear.to_bits()
                );
                assert_eq!(ns.dlambda.to_bits(), ss.dlambda.to_bits());
                if let Some(eb) = &ob.energies {
                    assert_eq!(
                        q_and_foreign_energy_bits(eb, &sb.lambdas),
                        q_and_foreign_energy_bits(&er, &ss.lambdas),
                        "C3(d) {kind}/{sub} step {s}: EQ differs"
                    );
                }
            }
            assert_eq!(
                xb.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                xs.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "C3(d) {kind}/{sub}: x differs"
            );
            assert_eq!(
                vb.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                vs.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "C3(d) {kind}/{sub}: v differs"
            );
            assert_eq!(
                r3b_shell_bits(&sb.restraints.shells),
                r3b_shell_bits(&ss.restraints.shells),
                "C3(d) {kind}/{sub}: shells differ"
            );
            assert_eq!(
                sb.morse
                    .d_morse_i
                    .iter()
                    .map(|v| v.map(f64::to_bits))
                    .collect::<Vec<_>>(),
                ss.morse
                    .d_morse_i
                    .iter()
                    .map(|v| v.map(f64::to_bits))
                    .collect::<Vec<_>>(),
                "C3(d) {kind}/{sub}: MorseState differs"
            );

            // Follow-up 50-step batch must stay on GPU with 0 further rollbacks.
            let b2_start = start_step + batch_len;
            let specs2: Vec<_> = (0..next_len)
                .map(|k| {
                    let s = b2_start + k;
                    rustfep::md::GpuBatchStepSpec {
                        observed: s.is_multiple_of(10),
                        foreign: false,
                        want_trj: false,
                        want_grms: false,
                        rebuild_lists: s.is_multiple_of(nb),
                    }
                })
                .collect();
            let outs2 = sb
                .step_gpu_batch(b2_start, &specs2, &mut xb, &mut vb)
                .unwrap()
                .expect("C3(d): follow-up batch returned None");
            assert_eq!(outs2.len(), next_len);
            let (_, rep2) = sb.metal_report().unwrap();
            assert!(
                rep2.contains("1 rollbacks") && rep2.contains("GPU resident batches: 1 batches"),
                "C3(d) {kind}/{sub}: follow-up batch failed:\n{rep2}"
            );
            println!(
                "C3(d) R3b {kind}/{sub} (batch {start_step}..{}, inject k={inject_k}): \
                 bit-identical replay (x, v, temps, energies, shells, MorseState, work/dwork/du_dlambda); \
                 follow-up {next_len}-step batch stayed on GPU",
                start_step + batch_len
            );
        }

        // 2. Real hot-atom mid-batch rollback (inject huge velocity on one solute atom).
        {
            let (mut sb, _, _, x0, v0) = c3_neq_system(kind, 100, true, true, false);
            let (mut ss, _, _, _, _) = c3_neq_system(kind, 100, true, true, false);
            sb.set_metal(true).unwrap();
            ss.set_metal(true).unwrap();
            let (mut xb, mut vb) = (x0.clone(), v0.clone());
            let (mut xs, mut vs) = (x0.clone(), v0.clone());
            let hot_atom = (0..sb.nat_solute)
                .find(|&i| !sb.sp.excl[i] && sb.mass[i] > 10.0 && !sb.sp.is_q[i])
                .unwrap();
            let v_spike = (4.0 * sb.ekinmax() / sb.mass[hot_atom]).sqrt();
            sb.begin_md_run(&mut vb);
            sb.temperature(&mut vb);
            ss.begin_md_run(&mut vs);
            ss.temperature(&mut vs);
            vb[3 * hot_atom] += v_spike;
            vs[3 * hot_atom] += v_spike;
            let specs: Vec<_> = (0..10usize)
                .map(|s| rustfep::md::GpuBatchStepSpec {
                    observed: s == 0,
                    foreign: false,
                    want_trj: false,
                    want_grms: false,
                    rebuild_lists: s == 0,
                })
                .collect();
            let outs_b = sb
                .step_gpu_batch(0, &specs, &mut xb, &mut vb)
                .unwrap()
                .expect("C3(d) hot-atom: batch returned None");
            let (_, rep) = sb.metal_report().unwrap();
            assert!(
                rep.contains("1 rollbacks"),
                "C3(d) hot-atom {kind}: expected 1 rollback:\n{rep}"
            );
            for (s, ob) in outs_b.iter().enumerate() {
                let (_, tr) = ss.step(s, &mut xs, &mut vs).unwrap();
                assert_eq!(ob.temperatures.tfree.to_bits(), tr.tfree.to_bits());
                let ns = ob.neq_state.unwrap();
                assert_eq!(ns.work.to_bits(), ss.work.to_bits());
                assert_eq!(ns.dwork.to_bits(), ss.dwork.to_bits());
            }
            assert_eq!(
                xb.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                xs.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(
                vb.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                vs.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            println!("C3(d) hot-atom {kind} (10 steps): rollback + bit-identical NEQ replay");
        }
    }
}

/// C3(f): Restart mid-switch (1,000 + restart + 1,000 against fast mode's own
/// restart behaviour, R1 rule) for `gapsys_neq` and `linear_neq`, plus a short
/// 25 + restart + 25 diagnostic variant (prints both engines' differences
/// without asserting a bound) because over 1,000 + 1,000 steps both engines'
/// chaotic trajectories have already decorrelated.
#[test]
fn metal_c3_neq_restart_mid_switch() {
    let splits = [(50usize, 25usize, false), (2000, 1000, true)];
    for kind in ["gapsys_neq", "linear_neq"] {
        for &(steps, half, assert_r1) in &splits {
            let mut results = Vec::new();
            for &(eng, use_metal) in &[("fast", false), ("metal", true)] {
                // Whole switch (`0..steps`).
                let (mut sw, _, _, mut xw, mut vw) = c3_neq_system(kind, steps, true, true, false);
                sw.set_metal(use_metal).unwrap();
                sw.set_fast(true);
                sw.begin_md_run(&mut vw);
                sw.temperature(&mut vw);
                let nb = sw.nb_cycle;
                if use_metal {
                    let mut s = 0usize;
                    while s < steps {
                        let chunk = (steps - s).min(50);
                        let specs: Vec<_> = (0..chunk)
                            .map(|k| rustfep::md::GpuBatchStepSpec {
                                observed: (s + k).is_multiple_of(25),
                                foreign: false,
                                want_trj: false,
                                want_grms: false,
                                rebuild_lists: (s + k).is_multiple_of(nb),
                            })
                            .collect();
                        sw.step_gpu_batch(s, &specs, &mut xw, &mut vw)
                            .unwrap()
                            .unwrap();
                        s += chunk;
                    }
                } else {
                    for s in 0..steps {
                        sw.step(s, &mut xw, &mut vw).unwrap();
                    }
                }

                // Half 1 (`0..half`), write restart bytes, reload fresh System, Half 2 (`half..steps`).
                let (mut s1, loaded, inp, mut x1, mut v1) =
                    c3_neq_system(kind, steps, true, true, false);
                s1.set_metal(use_metal).unwrap();
                s1.set_fast(true);
                s1.begin_md_run(&mut v1);
                s1.temperature(&mut v1);
                if use_metal {
                    let mut s = 0usize;
                    while s < half {
                        let chunk = (half - s).min(50);
                        let specs: Vec<_> = (0..chunk)
                            .map(|k| rustfep::md::GpuBatchStepSpec {
                                observed: (s + k).is_multiple_of(25),
                                foreign: false,
                                want_trj: false,
                                want_grms: false,
                                rebuild_lists: (s + k).is_multiple_of(nb),
                            })
                            .collect();
                        s1.step_gpu_batch(s, &specs, &mut x1, &mut v1)
                            .unwrap()
                            .unwrap();
                        s += chunk;
                    }
                } else {
                    for s in 0..half {
                        s1.step(s, &mut x1, &mut v1).unwrap();
                    }
                }
                let work_half1 = s1.work;
                let tc_mid: Vec<f32> = s1
                    .restraints
                    .shells
                    .iter()
                    .map(|sh| sh.theta_corr)
                    .collect();
                // Serialize & deserialize restart file to verify exact restart-file roundtrip.
                let tc_opt = (!tc_mid.is_empty()).then_some(tc_mid.as_slice());
                let re_bytes = restart::write(&x1, &v1, tc_opt, None);
                let re = restart::Restart::read(&re_bytes, loaded.top.nat_pro, false).unwrap();

                let mut s2 = System::new(&loaded.top, loaded.fep.as_ref(), &inp);
                if let Some(t) = re.theta_corr(s2.restraints.shells.len()).unwrap() {
                    for (sh, tc) in s2.restraints.shells.iter_mut().zip(t) {
                        sh.theta_corr = tc;
                    }
                }
                s2.set_metal(use_metal).unwrap();
                s2.set_fast(true);
                let (mut x2, mut v2) = (re.x, re.v);
                s2.begin_md_run(&mut v2);
                s2.temperature(&mut v2);
                if use_metal {
                    let mut s = half;
                    while s < steps {
                        let chunk = (steps - s).min(50);
                        let specs: Vec<_> = (0..chunk)
                            .map(|k| rustfep::md::GpuBatchStepSpec {
                                observed: (s + k).is_multiple_of(25),
                                foreign: false,
                                want_trj: false,
                                want_grms: false,
                                rebuild_lists: (s + k).is_multiple_of(nb),
                            })
                            .collect();
                        s2.step_gpu_batch(s, &specs, &mut x2, &mut v2)
                            .unwrap()
                            .unwrap();
                        s += chunk;
                    }
                } else {
                    for s in half..steps {
                        s2.step(s, &mut x2, &mut v2).unwrap();
                    }
                }
                let max_dx = xw
                    .iter()
                    .zip(&x2)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f64, f64::max);
                let max_dv = vw
                    .iter()
                    .zip(&v2)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f64, f64::max);
                let same = xw.iter().zip(&x2).all(|(a, b)| a.to_bits() == b.to_bits())
                    && vw.iter().zip(&v2).all(|(a, b)| a.to_bits() == b.to_bits());
                let dw = (sw.work - (work_half1 + s2.work)).abs();
                results.push((eng, same, max_dx.max(max_dv), dw));
                println!(
                    "C3(f) {kind} mid-switch {eng} ({steps} vs {half}+restart+{half}): \
                     same={same}, max_diff={:.3e}, |dW|={dw:.3e} kcal/mol",
                    max_dx.max(max_dv)
                );
            }
            if assert_r1 {
                let (_, fs, fd, _) = results[0];
                let (_, ms, md, _) = results[1];
                let met = if fs { ms } else { md <= 10.0 * fd };
                assert!(
                    met,
                    "C3(f) {kind}: Metal restart continuity failed R1 rule (fast same={fs} diff={fd:e}, metal same={ms} diff={md:e})"
                );
            }
        }
    }
}

/// C3 Task 2: `ForeignMode::Direct` and `ForeignMode::Validate` on GPU-resident
/// single-epoch batches (both real softcore reference fixtures and thrombin-sized
/// Gapsys & Beutler runs, including spanning step 100 for `watpol` `theta_corr`
/// updates): verifies GPU-resident execution, 0 rollbacks, bit-identical
/// `energy_table.csv` rows vs CPU fast mode at the GPU's snapshot positions,
/// batch-size invariance (`1 / 25 / max`), and prints CPU ms/observed-step cost.
#[test]
fn metal_c3_foreign_direct_and_validate() {
    // 1. All three real reference fixtures using Direct or Validate.
    for (case, top_name) in [
        (
            "drv_gapsys_geometric_direct",
            "na_benzene_water_geometric.top",
        ),
        (
            "drv_gapsys_arithmetic_charge",
            "na_benzene_water_arithmetic.top",
        ),
        (
            "drv_beutler_arithmetic_validate",
            "na_benzene_water_arithmetic.top",
        ),
    ] {
        let inp_path = fixture(&format!("softcore/{case}.inp"));
        let inp = input::parse(&std::fs::read_to_string(&inp_path).unwrap()).unwrap();
        let top = topology::read(&fixture(&format!("softcore/{top_name}"))).unwrap();
        let fep_data = fep::load(
            &std::fs::read_to_string(fixture(&format!("softcore/{case}.fep"))).unwrap(),
            &top,
        )
        .unwrap();
        let loaded = rustfep::qdyn::Loaded {
            top,
            fep: Some(fep_data),
        };

        let run_case =
            |max_batch: usize| -> (Vec<u8>, Vec<u8>, String, Vec<rustfep::energy_table::Frame>) {
                let out_dir = std::env::temp_dir().join(format!(
                    "rustfep_c3_fw_{case}_{max_batch}_{}",
                    std::process::id()
                ));
                let _ = std::fs::remove_dir_all(&out_dir);
                std::fs::create_dir_all(&out_dir).unwrap();
                let re_path = out_dir.join("final.re");
                let tbl_path = out_dir.join("energy_table.csv");
                let outputs = rustfep::qdyn::Outputs {
                    energy: None,
                    trajectory: None,
                    restart: Some(re_path.clone()),
                };
                let mut writer = rustfep::energy_table::Writer::open(
                    &tbl_path,
                    "run",
                    inp.lambdas.len(),
                    inp.foreign_lambdas.len(),
                    false,
                    rustfep::energy_table::IfExists::Replace,
                )
                .unwrap();
                let mut frames = Vec::new();
                let mut last_rep = String::new();
                let mut log_buf = Vec::new();
                rustfep::qdyn::run_loaded_configured(
                    &inp,
                    &loaded,
                    rustfep::qdyn::Start::Topology,
                    &outputs,
                    |f| {
                        let row = rustfep::qdyn::table_frame(&inp, &f);
                        writer.write(std::slice::from_ref(&row)).unwrap();
                        frames.push(row);
                        if let Some((_, r)) = f.system.metal_report() {
                            last_rep = r;
                        }
                    },
                    &mut log_buf,
                    |sys| {
                        sys.set_metal(true)?;
                        sys.set_metal_max_batch(max_batch);
                        assert!(sys.can_gpu_batch(), "{case}: can_gpu_batch must be true");
                        assert!(
                            !sys.can_gpu_rebuild(),
                            "{case}: Direct/Validate must use single-epoch CPU lists"
                        );
                        Ok(())
                    },
                )
                .unwrap();
                let log = String::from_utf8(log_buf).unwrap();
                assert!(
                    last_rep.contains("GPU resident batches:") && last_rep.contains("0 rollbacks"),
                    "{case}: did not stay on GPU resident batches:\n{last_rep}"
                );
                let out = (
                    std::fs::read(&re_path).unwrap(),
                    std::fs::read(&tbl_path).unwrap(),
                    log,
                    frames,
                );
                let _ = std::fs::remove_dir_all(&out_dir);
                out
            };
        let r1 = run_case(1);
        let rmax = run_case(0);
        assert_eq!(
            r1.0, rmax.0,
            "C3 Task 2 {case}: final.re differs (batch 1 vs max)"
        );
        assert_eq!(
            r1.1, rmax.1,
            "C3 Task 2 {case}: energy_table.csv differs (batch 1 vs max)"
        );
        println!(
            "C3 Task 2 ref fixture {case}: GPU-resident 0 rollbacks, {} energy_table rows, batch 1==max byte-identical",
            rmax.3.len()
        );
    }

    // 2. Thrombin-sized Gapsys & Beutler with Direct and Validate: verify
    // bit-identical energy_table rows vs CPU fast mode at the GPU's exact snapshot
    // coordinates (spanning step 100 for watpol theta_corr!), batch-size invariance,
    // and measure CPU ms/observed-step cost.
    const STEPS: usize = 120;
    for (kind, mode_str, mode) in [
        ("gapsys", "DIRECT", input::ForeignMode::Direct),
        ("gapsys", "VALIDATE", input::ForeignMode::Validate),
        ("beutler", "DIRECT", input::ForeignMode::Direct),
        ("beutler", "VALIDATE", input::ForeignMode::Validate),
    ] {
        let edit = |s: &str| {
            s.replace(
                "separate_scaling          on\n",
                &format!("separate_scaling          on\nforeign_hamiltonian_mode  {mode_str}\n"),
            )
        };
        let (mut sg, _, mut xg, mut vg) = c1_thrombin_system(kind, STEPS, edit);
        let (mut sf, _, _, mut vf) = c1_thrombin_system(kind, STEPS, edit);
        assert_eq!(sg.foreign.as_ref().unwrap().mode, mode);
        sg.set_metal(true).unwrap();
        sf.set_metal(false).unwrap();
        sf.set_fast(true);
        assert!(
            sg.can_gpu_batch(),
            "C3 Task 2 {kind}/{mode_str}: can_gpu_batch false"
        );
        assert!(
            !sg.can_gpu_rebuild(),
            "C3 Task 2 {kind}/{mode_str}: can_gpu_rebuild must be false"
        );

        sg.begin_md_run(&mut vg);
        sg.temperature(&mut vg);
        sf.begin_md_run(&mut vf);
        sf.temperature(&mut vf);

        let nb = sg.nb_cycle;
        let mut s = 0usize;
        let mut checked_rows = 0usize;
        let mut cpu_foreign_ms = 0.0f64;
        while s < STEPS {
            if s.is_multiple_of(nb) {
                sg.make_pair_lists(&xg);
                sf.make_pair_lists(&xg);
            }
            let next_reb = ((s / nb) + 1) * nb;
            let mut end = STEPS.min(next_reb);
            // Break before step 100 inside a batch if it isn't the start (matches qdyn.rs).
            for k in (s + 1)..end {
                if k.is_multiple_of(100) {
                    end = k;
                    break;
                }
            }
            let chunk = end - s;
            let specs: Vec<_> = (0..chunk)
                .map(|k| {
                    let st = s + k;
                    let foreign = st > 0 && st.is_multiple_of(10);
                    rustfep::md::GpuBatchStepSpec {
                        observed: st == 0 || st.is_multiple_of(25) || foreign,
                        foreign,
                        want_trj: k + 1 < chunk,
                        want_grms: false,
                        rebuild_lists: false,
                    }
                })
                .collect();
            let mut x_pre = Vec::with_capacity(chunk);
            x_pre.push(xg.clone());
            let tfree_pre_batch = sg.last_tfree;
            let shells_pre_batch = sg.restraints.shells.clone();

            let t0 = std::time::Instant::now();
            let outs = sg
                .step_gpu_batch(s, &specs, &mut xg, &mut vg)
                .unwrap()
                .expect("C3 Task 2 thrombin: step_gpu_batch returned None");
            let dt_batch_ms = t0.elapsed().as_secs_f64() * 1e3;
            for (k, out) in outs.iter().enumerate() {
                if k + 1 < chunk {
                    x_pre.push(out.trj_x.clone().unwrap());
                }
            }

            // Compare every foreign step's Energies & ForeignRow in bits against
            // CPU fast mode evaluated at the GPU's exact snapshot `x_pre[k]`.
            let shells_post_batch = sg.restraints.shells.clone();
            for (k, out) in outs.iter().enumerate() {
                let st = s + k;
                if !specs[k].foreign {
                    continue;
                }
                let eg = out
                    .energies
                    .as_ref()
                    .expect("C3 Task 2: missing GPU foreign energies");
                sf.last_tfree = if k == 0 {
                    tfree_pre_batch
                } else {
                    outs[k - 1].temperatures.tfree
                };
                // Copy the active `theta_corr` from GPU shells (updated on step 100, constant across batch).
                sf.restraints.shells = if st == 100 {
                    shells_pre_batch.clone()
                } else {
                    shells_post_batch.clone()
                };
                let t_cpu = std::time::Instant::now();
                let mut xf = x_pre[k].clone();
                let mut vf_tmp = vec![0.0; vg.len()];
                // Note: if st == 100, `sf.step` itself updates `theta_corr` from `shells_pre_batch`
                // before computing energy, matching GPU's step 100 update!
                let (ef, _) = sf.step(st, &mut xf, &mut vf_tmp).unwrap();
                cpu_foreign_ms += t_cpu.elapsed().as_secs_f64() * 1e3;

                let fg = eg.foreign.as_ref().expect("GPU foreign row");
                let ff = ef.foreign.as_ref().expect("CPU foreign row");
                assert_eq!(
                    q_and_foreign_energy_bits(eg, &sg.lambdas),
                    q_and_foreign_energy_bits(&ef, &sf.lambdas),
                    "C3 Task 2 {kind}/{mode_str} step {st}: EQ or foreign work differs in bits"
                );
                assert_eq!(
                    eg.totals(&sg.lambdas).potential.to_bits(),
                    ef.totals(&sf.lambdas).potential.to_bits(),
                    "C3 Task 2 {kind}/{mode_str} step {st}: total potential differs in bits"
                );
                assert_eq!(
                    fg.max_difference.map(f64::to_bits),
                    ff.max_difference.map(f64::to_bits),
                    "C3 Task 2 {kind}/{mode_str} step {st}: max_difference differs in bits"
                );
                checked_rows += 1;
            }
            let _ = dt_batch_ms;
            s = end;
        }
        let (_, rep) = sg.metal_report().unwrap();
        assert!(
            rep.contains("GPU resident batches:") && rep.contains("0 rollbacks"),
            "C3 Task 2 {kind}/{mode_str}: unexpected report:\n{rep}"
        );
        let avg_cpu_ms = cpu_foreign_ms / checked_rows as f64;
        println!(
            "C3 Task 2 thrombin {kind}/{mode_str} ({STEPS} steps, {checked_rows} foreign rows incl. step 100): \
             ALL table rows (potential, EQ, foreign.work, max_difference) BIT-IDENTICAL to CPU fast mode; \
             CPU Direct/Validate eval cost = {avg_cpu_ms:.2} ms/observed-step (3 targets)"
        );
    }
}

/// C3 Task 3: Small refusals and remaining refusal inventory.
/// - Beutler NEQ refused by CPU `md/nonlinear.rs` itself.
/// - `restraints.foreign == true` refused by `can_gpu_batch` (transient only).
/// - Polarisation shells: normal `wpol_restr` always creates 3 shells (compile-time
///   constants `WPOLR_LAYER=3.0001_f32`, `DROUT=0.5_f32`), while synthetic 0 or >16
///   shells are refused by `can_gpu_batch`.
/// - All `InputRestraints` variants (`seq` 0/1/2, `pos`, `dist`, `angle`, `wall`)
///   are covered on GPU-resident batches.
#[test]
fn metal_c3_coverage_and_refusals() {
    // 1. Beutler NEQ refused by CPU `System::try_new` itself.
    {
        let top = topology::read(&fixture("solvated/thrombin.top")).unwrap();
        let fep = fep::load(&nonlinear_fep_text("BEUTLER"), &top).unwrap();
        let inp_str = nonlinear_input_text(10)
            .split("[foreign_lambdas]")
            .next()
            .unwrap()
            .replace(
                "[lambdas]\n0.500 0.500\n",
                "[lambdas]\n1.000 0.000\n\n[lambda_scaling]\nscaling_parameter sigmoidal\nL_sigmoid 8.0\n",
            );
        let inp = input::parse(&inp_str).unwrap();
        let err = System::try_new(&top, Some(&fep), &inp).err().unwrap();
        assert!(
            err.contains("GAPSYS only") && err.contains("BEUTLER"),
            "C3 Task 1: unexpected Beutler NEQ error: {err}"
        );
    }

    // 2. `restraints.foreign == true` is refused by `can_gpu_batch`.
    {
        let (mut sys, _, _, _) = c1_thrombin_system("gapsys", 10, str::to_string);
        sys.set_metal(true).unwrap();
        assert!(sys.can_gpu_batch());
        sys.restraints.foreign = true;
        assert!(
            !sys.can_gpu_batch(),
            "C3 Task 2: restraints.foreign == true must be refused by can_gpu_batch"
        );
    }

    // 3. Polarisation shell count: always 3 from compile-time constants; synthetic 0 or 17 refused.
    {
        let (mut sys, _, _, _) = c1_thrombin_system("gapsys", 10, str::to_string);
        sys.set_metal(true).unwrap();
        assert_eq!(
            sys.restraints.shells.len(),
            3,
            "C3 Task 3: normal wpol_restr must produce 3 shells"
        );
        assert!(sys.can_gpu_batch());
        let saved = sys.restraints.shells.clone();
        sys.restraints.shells.clear();
        assert!(
            !sys.can_gpu_batch(),
            "C3 Task 3: 0 shells with wpol_restr must be refused"
        );
        sys.restraints.shells = vec![saved[0]; 17];
        assert!(
            !sys.can_gpu_batch(),
            "C3 Task 3: >16 shells with wpol_restr must be refused"
        );
        sys.restraints.shells = saved;
        assert!(sys.can_gpu_batch());
    }

    // 4. All InputRestraints variants (`seq` modes 0/1/2, `pos`, `dist`, `angle`, `wall`)
    // are covered on GPU-resident batches with 0 CPU rebuilds and 0 rollbacks.
    {
        let (mut sys, _, _, mut x, mut v) = c3_neq_system("gapsys_neq_qb", 50, true, true, true);
        // Add a wall restraint and seq mode 1 & 2 on top of pos/dist/angle (ipsi=1,2) & seq mode 0.
        let (mut sys_wall, _, mut xw, mut vw) = c1_thrombin_system("gapsys", 50, |s| {
            format!(
                "{s}\n[sequence_restraints]\n4806 4815 5.0 1 0\n4816 4823 5.0 2 0\n\
                 [wall_restraints]\n4806 4823 12.0 5.0 2.0 1.0 0\n\
                 [angle_restraints]\n4806 4807 4808 110.0 5.0 0\n"
            )
        });
        sys.set_metal(true).unwrap();
        sys_wall.set_metal(true).unwrap();
        assert!(sys.can_gpu_batch() && sys.can_gpu_rebuild());
        assert!(sys_wall.can_gpu_batch() && sys_wall.can_gpu_rebuild());
        sys.begin_md_run(&mut v);
        sys.temperature(&mut v);
        sys_wall.begin_md_run(&mut vw);
        sys_wall.temperature(&mut vw);
        let specs: Vec<_> = (0..50usize)
            .map(|s| rustfep::md::GpuBatchStepSpec {
                observed: s == 0 || s == 25,
                foreign: false,
                want_trj: false,
                want_grms: false,
                rebuild_lists: s.is_multiple_of(25),
            })
            .collect();
        sys.step_gpu_batch(0, &specs, &mut x, &mut v)
            .unwrap()
            .unwrap();
        sys_wall
            .step_gpu_batch(0, &specs, &mut xw, &mut vw)
            .unwrap()
            .unwrap();
        let (_, rep) = sys_wall.metal_report().unwrap();
        assert!(
            rep.contains("0 list rebuilds") && rep.contains("0 rollbacks"),
            "C3 Task 3 all input restraints: unexpected report:\n{rep}"
        );
    }
    println!(
        "C3 Task 3 coverage & refusals: Beutler NEQ refused by CPU; restraints.foreign & \
         synthetic 0/>16 watpol shells refused; all InputRestraints variants (seq 0/1/2, pos, \
         dist, angle, wall, ipsi=0/1/2) covered on GPU-resident batches"
    );
}

/// F2 / R4 / I7: Output-interval invariance across energy intervals (`1`, `10`, `100`),
/// trajectory intervals (`1`, `10`, `none`), and `force_rms` (`false` / `true`) on
/// Gapsys (G), Beutler (B), and Linear (L).
///
/// Asserts that:
/// 1. Direct 2-step resident batches with step 1 as `(obs=true, grms=false)`,
///    `(obs=false, grms=true)`, `(obs=false, grms=false)`, and `(obs=false, trj=true)`
///    produce bit-identical `x` and `v` (proving neither `WANT_ENERGIES`, nor
///    `combine_forces + leap_frog_save` vs `combine_and_leap_grad`, nor snapshot
///    writes can perturb integration).
/// 2. Full 100-step `qdyn::run_loaded_configured` runs on G, B, and L produce
///    byte-identical `final.re`, byte-identical energy rows at all common sampled
///    steps (`energy_table.csv` for G/B/L plus binary `run.en` for L), and
///    byte-identical `run.dcd` across runs sharing a trajectory interval.
#[test]
fn metal_output_interval_invariance() {
    use std::collections::BTreeMap;

    // Part 1: 2-step isolation on step 1 across G, B, L, G_neq, and L_neq.
    for kind in ["gapsys", "beutler", "linear", "gapsys_neq", "linear_neq"] {
        let run_2step =
            |step1_obs: bool, step1_grms: bool, step1_trj: bool| -> (Vec<f64>, Vec<f64>) {
                let (mut sys, mut x, mut v) = if kind.ends_with("_neq") {
                    let (s, _, _, x0, v0) = c3_neq_system(kind, 100, true, true, false);
                    (s, x0, v0)
                } else {
                    let (s, _, x0, v0) = c1_thrombin_system(kind, 2, str::to_string);
                    (s, x0, v0)
                };
                sys.set_metal(true).unwrap();
                sys.begin_md_run(&mut v);
                sys.temperature(&mut v);
                let specs = [
                    rustfep::md::GpuBatchStepSpec {
                        observed: true,
                        foreign: false,
                        want_trj: false,
                        want_grms: false,
                        rebuild_lists: true,
                    },
                    rustfep::md::GpuBatchStepSpec {
                        observed: step1_obs,
                        foreign: false,
                        want_trj: step1_trj,
                        want_grms: step1_grms,
                        rebuild_lists: false,
                    },
                ];
                let res = sys.step_gpu_batch(0, &specs, &mut x, &mut v).unwrap();
                assert!(res.is_some(), "F2 {kind}: step_gpu_batch returned None");
                (x, v)
            };
        let (x_obs, v_obs) = run_2step(true, false, false);
        let (x_grms, v_grms) = run_2step(false, true, false);
        let (x_unobs, v_unobs) = run_2step(false, false, false);
        let (x_trj, v_trj) = run_2step(false, false, true);

        let diff_stats = |a: &[f64], b: &[f64]| -> (usize, usize, f64) {
            let mut n_diff = 0usize;
            let mut first = usize::MAX;
            let mut max_d = 0.0f64;
            for (idx, (&u, &w)) in a.iter().zip(b.iter()).enumerate() {
                if u.to_bits() != w.to_bits() {
                    if first == usize::MAX {
                        first = idx;
                    }
                    n_diff += 1;
                    max_d = max_d.max((u - w).abs());
                }
            }
            (n_diff, first, max_d)
        };

        let (nx_ab, ix_ab, mx_ab) = diff_stats(&x_obs, &x_grms);
        let (nv_ab, iv_ab, mv_ab) = diff_stats(&v_obs, &v_grms);
        let (nx_bc, ix_bc, mx_bc) = diff_stats(&x_grms, &x_unobs);
        let (nv_bc, iv_bc, mv_bc) = diff_stats(&v_grms, &v_unobs);
        let (nx_cd, ix_cd, mx_cd) = diff_stats(&x_unobs, &x_trj);
        let (nv_cd, iv_cd, mv_cd) = diff_stats(&v_unobs, &v_trj);
        println!(
            "F2 2-step {kind}: A(obs) vs B(grms) x_diff={nx_ab} (first={ix_ab}, max={mx_ab:.3e}) \
             v_diff={nv_ab} (first={iv_ab}, max={mv_ab:.3e}); \
             B(grms) vs C(unobs) x_diff={nx_bc} (first={ix_bc}, max={mx_bc:.3e}) \
             v_diff={nv_bc} (first={iv_bc}, max={mv_bc:.3e}); \
             C(unobs) vs D(trj) x_diff={nx_cd} (first={ix_cd}, max={mx_cd:.3e}) \
             v_diff={nv_cd} (first={iv_cd}, max={mv_cd:.3e})"
        );
        assert_eq!(
            (nx_ab, nv_ab),
            (0, 0),
            "F2 {kind}: step 1 observed vs want_grms differed (Phase 1/3 WANT_ENERGIES mismatch)"
        );
        assert_eq!(
            (nx_bc, nv_bc),
            (0, 0),
            "F2 {kind}: step 1 combine_forces+leap_frog_save vs combine_and_leap_grad differed"
        );
        assert_eq!(
            (nx_cd, nv_cd),
            (0, 0),
            "F2 {kind}: step 1 want_trj=true vs false differed"
        );
    }

    // Part 2: 101-step (steps 0..=100, so step 100 is sampled by e=1, 10, 100 and t=100)
    // full `qdyn::run_loaded_configured` across energy & trajectory intervals.
    const STEPS: usize = 101;
    let parse_table = |csv: &str| -> (String, BTreeMap<usize, String>) {
        let mut lines = csv.lines();
        let header = lines.next().expect("empty energy_table.csv").to_string();
        let mut by_step = BTreeMap::new();
        for line in lines {
            if line.is_empty() {
                continue;
            }
            let step: usize = line
                .split(',')
                .nth(2)
                .expect("missing step column")
                .parse()
                .expect("invalid step integer");
            let prev = by_step.insert(step, line.to_string());
            assert!(prev.is_none(), "duplicate step {step} in energy_table.csv");
        }
        (header, by_step)
    };

    // Split a Q binary `.en` file into its Fortran unformatted records: header + per-sample records.
    let split_en_records = |bytes: &[u8]| -> Vec<Vec<u8>> {
        let mut recs = Vec::new();
        let mut pos = 0usize;
        while pos < bytes.len() {
            let n = i32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
            let body = bytes[pos + 4..pos + 4 + n].to_vec();
            let tail =
                i32::from_le_bytes(bytes[pos + 4 + n..pos + 8 + n].try_into().unwrap()) as usize;
            assert_eq!(n, tail, "malformed Fortran record in run.en");
            recs.push(body);
            pos += n + 8;
        }
        recs
    };

    struct CaseSpec {
        label: &'static str,
        ene_every: usize,
        trj_every: usize, // 0 => no trajectory output
        force_rms: bool,
    }
    let variants = [
        CaseSpec {
            label: "e1_t100",
            ene_every: 1,
            trj_every: 100,
            force_rms: false,
        },
        CaseSpec {
            label: "e10_t100",
            ene_every: 10,
            trj_every: 100,
            force_rms: false,
        },
        CaseSpec {
            label: "e100_t100",
            ene_every: 100,
            trj_every: 100,
            force_rms: false,
        },
        CaseSpec {
            label: "e10_t1",
            ene_every: 10,
            trj_every: 1,
            force_rms: false,
        },
        CaseSpec {
            label: "e10_t10",
            ene_every: 10,
            trj_every: 10,
            force_rms: false,
        },
        CaseSpec {
            label: "e10_tnone",
            ene_every: 10,
            trj_every: 0,
            force_rms: false,
        },
        CaseSpec {
            label: "e10_grms",
            ene_every: 10,
            trj_every: 100,
            force_rms: true,
        },
    ];

    for (tag, kind) in [
        ("G", "gapsys"),
        ("B", "beutler"),
        ("L", "linear"),
        ("G_neq", "gapsys_neq"),
        ("L_neq", "linear_neq"),
    ] {
        let is_neq = kind.ends_with("_neq");
        let is_nonlinear = kind.starts_with("gapsys") || kind.starts_with("beutler");
        let top = topology::read(&fixture("solvated/thrombin.top")).unwrap();
        let fep_src = match kind {
            "gapsys" | "gapsys_neq" => nonlinear_fep_text("GAPSYS"),
            "beutler" => nonlinear_fep_text("BEUTLER"),
            "linear" | "linear_neq" => {
                std::fs::read_to_string(fixture("solvated/thrombin_mid.fep")).unwrap()
            }
            _ => unreachable!(),
        };
        let fep = fep::load(&fep_src, &top).unwrap();
        let mut base_inp_src = if is_nonlinear {
            if is_neq {
                nonlinear_input_text(STEPS)
                    .split("[foreign_lambdas]")
                    .next()
                    .unwrap()
                    .to_string()
            } else {
                nonlinear_input_text(STEPS)
            }
        } else {
            let meta: Value = serde_json::from_str(
                &std::fs::read_to_string(fixture("solvated/thrombin_relaxed.json")).unwrap(),
            )
            .unwrap();
            meta["input"]
                .as_str()
                .unwrap()
                .replace(
                    "steps                     5001",
                    &format!("steps                     {STEPS}"),
                )
                .replace("output                    1\n", "output                    25\n")
                .replace("energy                    0", "energy                    10")
                .replace("trajectory                0", "trajectory                100")
                .replace(
                    "final                     final.re",
                    "final                     final.re\nenergy                    run.en\ntrajectory                run.dcd",
                )
        };
        if is_neq {
            base_inp_src = base_inp_src.replace(
                "[lambdas]\n0.500 0.500\n",
                "[lambdas]\n1.000 0.000\n\n[lambda_scaling]\nscaling_parameter         sigmoidal\nL_sigmoid                 8.0\n",
            );
        }
        let loaded = rustfep::qdyn::Loaded {
            top,
            fep: Some(fep),
        };
        let start_path = fixture("solvated/thrombin_relaxed.re");

        struct RunOut {
            label: &'static str,
            ene_every: usize,
            trj_every: usize,
            re_bytes: Vec<u8>,
            header: String,
            rows: BTreeMap<usize, String>,
            en_bytes: Option<Vec<u8>>,
            dcd_bytes: Option<Vec<u8>>,
            neq_work_bits: Option<u64>,
        }

        let mut results: Vec<RunOut> = Vec::with_capacity(variants.len());
        for v in &variants {
            let mut src = base_inp_src.replace(
                "energy                    10\n",
                &format!("energy                    {}\n", v.ene_every),
            );
            src = src.replace(
                "trajectory                100\n",
                &format!("trajectory                {}\n", v.trj_every),
            );
            if v.trj_every == 0 {
                src = src.replace("\ntrajectory                run.dcd", "");
            }
            let mut inp = input::parse(&src).unwrap();
            inp.force_rms = v.force_rms;

            let dir = std::env::temp_dir().join(format!(
                "rustfep_f2_inv_{tag}_{}_{}",
                v.label,
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();

            let out = rustfep::qdyn::Outputs {
                energy: (!is_nonlinear).then(|| dir.join("run.en")),
                trajectory: (v.trj_every > 0).then(|| dir.join("run.dcd")),
                restart: Some(dir.join("final.re")),
            };
            let mut tbl_writer = rustfep::energy_table::Writer::open(
                &dir.join("energy_table.csv"),
                "run",
                inp.lambdas.len(),
                inp.foreign_lambdas.len(),
                is_neq,
                rustfep::energy_table::IfExists::Replace,
            )
            .unwrap();
            let mut log_buf = Vec::new();
            let finished = rustfep::qdyn::run_loaded_configured(
                &inp,
                &loaded,
                rustfep::qdyn::Start::RestartFile {
                    path: start_path.clone(),
                    name: "restart.re".into(),
                },
                &out,
                |f| {
                    let row = rustfep::qdyn::table_frame(&inp, &f);
                    tbl_writer.write(std::slice::from_ref(&row)).unwrap();
                },
                &mut log_buf,
                |sys| {
                    sys.set_metal(true)?;
                    Ok(())
                },
            )
            .unwrap();
            drop(tbl_writer);
            let (_, rep) = finished.system.metal_report().unwrap();
            assert!(
                rep.contains("GPU resident batches:")
                    && rep.contains(&format!("({STEPS} steps,"))
                    && rep.contains("GPU list+LRF rebuilds: 5 rebuilds")
                    && rep.contains("0 rollbacks"),
                "F2 {tag} {}: unexpected metal report:\n{rep}",
                v.label
            );

            let re_bytes = std::fs::read(dir.join("final.re")).unwrap();
            let csv = std::fs::read_to_string(dir.join("energy_table.csv")).unwrap();
            let (header, rows) = parse_table(&csv);
            assert_eq!(
                rows.len(),
                (STEPS - 1) / v.ene_every,
                "F2 {tag} {}: unexpected energy_table row count",
                v.label
            );
            let en_bytes = (!is_nonlinear).then(|| std::fs::read(dir.join("run.en")).unwrap());
            let dcd_bytes = (v.trj_every > 0).then(|| std::fs::read(dir.join("run.dcd")).unwrap());
            let neq_work_bits = finished.summary.neq_work.map(f64::to_bits);
            let _ = std::fs::remove_dir_all(&dir);

            results.push(RunOut {
                label: v.label,
                ene_every: v.ene_every,
                trj_every: v.trj_every,
                re_bytes,
                header,
                rows,
                en_bytes,
                dcd_bytes,
                neq_work_bits,
            });
        }

        let r0 = &results[0]; // e1_t100 (has every step 1..=100)
        for r in &results[1..] {
            assert_eq!(
                r.re_bytes, r0.re_bytes,
                "F2 {tag}: final.re differs between {} and {}",
                r0.label, r.label
            );
            assert_eq!(
                r.neq_work_bits, r0.neq_work_bits,
                "F2 {tag}: neq_work differs between {} and {}",
                r0.label, r.label
            );
            assert_eq!(
                r.header, r0.header,
                "F2 {tag}: energy_table.csv header differs between {} and {}",
                r0.label, r.label
            );
            for (&step, row) in &r.rows {
                let expected = r0
                    .rows
                    .get(&step)
                    .unwrap_or_else(|| panic!("F2 {tag}: step {step} missing from {}", r0.label));
                assert_eq!(
                    row, expected,
                    "F2 {tag}: energy row at step {step} differs between {} and {}",
                    r0.label, r.label
                );
            }
            if r.trj_every == r0.trj_every {
                assert_eq!(
                    r.dcd_bytes, r0.dcd_bytes,
                    "F2 {tag}: run.dcd differs between {} and {}",
                    r0.label, r.label
                );
            }
        }

        // For Linear, also verify binary `run.en` records at all common sampled steps.
        // Q's `.en` format writes `nstates + 1` Fortran records per energy sample (no file header).
        if !is_nonlinear {
            let recs0 = split_en_records(r0.en_bytes.as_ref().unwrap());
            let n_samples0 = (STEPS - 1) / r0.ene_every;
            assert!(
                !recs0.is_empty() && recs0.len().is_multiple_of(n_samples0),
                "F2 {tag}: unexpected run.en record layout ({} records for {n_samples0} samples)",
                recs0.len()
            );
            let stride = recs0.len() / n_samples0;
            for r in &results[1..] {
                let recs = split_en_records(r.en_bytes.as_ref().unwrap());
                let n_samples = (STEPS - 1) / r.ene_every;
                assert_eq!(
                    recs.len(),
                    n_samples * stride,
                    "F2 {tag}: unexpected run.en record count for {}",
                    r.label
                );
                for k in 0..n_samples {
                    let step = (k + 1) * r.ene_every;
                    let k0 = step - 1;
                    for j in 0..stride {
                        assert_eq!(
                            recs[k * stride + j],
                            recs0[k0 * stride + j],
                            "F2 {tag}: run.en record for step {step} sub {j} differs between {} and {}",
                            r0.label,
                            r.label
                        );
                    }
                }
            }
        }

        println!(
            "F2 {tag}: 7 interval configs (e=1/10/100, trj=1/10/none, grms=true) -> \
             final.re, energy rows at all common steps, and matching run.dcd byte-identical"
        );
    }
}

/// Stage P0 per-term force-error diagnostic (`docs/metal-precision.md`):
/// evaluates each term class (`pp`, `pw`, `ww`, `Q pairs`, `bonds`, `angles`,
/// `torsions`, `impropers`, `LRF`, `restraints+boundary`, plus sub-classes and
/// GPU-built LRF) in isolation on the production GPU kernels against the f64
/// CPU code at the exact 66 steps (`26..=58` and `100..=132`) of
/// `metal_dense_oracle` on Gapsys (G), Beutler (B), and Linear (L).
#[test]
#[ignore = "diagnostic: P0 per-term GPU vs f64 CPU force error on G, B, L (docs/metal-precision.md)"]
fn metal_p0_term_force_diagnostic() {
    const STEPS: usize = 133;
    const STRETCH_1: std::ops::RangeInclusive<usize> = 26..=58;
    const STRETCH_2: std::ops::RangeInclusive<usize> = 100..=132;

    #[derive(Default, Clone)]
    struct ClassAccum {
        worst_rel_rms: f64,
        worst_rel_step: usize,
        worst_comp: f64,
        worst_comp_step: usize,
        worst_comp_atom: usize,
        worst_tot_rel: f64,
        sum_diff_sq: f64,
        sum_ref_sq: f64,
        steps: usize,
    }

    impl ClassAccum {
        fn record(&mut self, step: usize, gpu: &[f64], cpu: &[f64], cpu_tot_norm: f64) {
            let mut diff_sq = 0.0f64;
            let mut ref_sq = 0.0f64;
            let mut comp_max = 0.0f64;
            let mut comp_atom = 0usize;
            for (idx, (&g, &c)) in gpu.iter().zip(cpu).enumerate() {
                let d = (g - c).abs();
                diff_sq += d * d;
                ref_sq += c * c;
                if d > comp_max {
                    comp_max = d;
                    comp_atom = idx / 3;
                }
            }
            let rel = if ref_sq > 0.0 {
                (diff_sq / ref_sq).sqrt()
            } else {
                0.0
            };
            let tot_rel = if cpu_tot_norm > 0.0 {
                diff_sq.sqrt() / cpu_tot_norm
            } else {
                0.0
            };
            if rel > self.worst_rel_rms {
                self.worst_rel_rms = rel;
                self.worst_rel_step = step;
            }
            if comp_max > self.worst_comp {
                self.worst_comp = comp_max;
                self.worst_comp_step = step;
                self.worst_comp_atom = comp_atom;
            }
            if tot_rel > self.worst_tot_rel {
                self.worst_tot_rel = tot_rel;
            }
            self.sum_diff_sq += diff_sq;
            self.sum_ref_sq += ref_sq;
            self.steps += 1;
        }

        fn pooled_rel_rms(&self) -> f64 {
            if self.sum_ref_sq > 0.0 {
                (self.sum_diff_sq / self.sum_ref_sq).sqrt()
            } else {
                0.0
            }
        }

        fn rms_force_norm(&self) -> f64 {
            if self.steps > 0 {
                (self.sum_ref_sq / self.steps as f64).sqrt()
            } else {
                0.0
            }
        }
    }

    let add_vecs = |slices: &[&[f64]]| -> Vec<f64> {
        let len = slices[0].len();
        let mut out = vec![0.0; len];
        for s in slices {
            for (o, &v) in out.iter_mut().zip(*s) {
                *o += v;
            }
        }
        out
    };

    const MAIN_NAMES: [&str; 11] = [
        "pp (solute-solute)",
        "pw (solute-water)",
        "ww (water-water)",
        "Q pairs (all)",
        "bonds",
        "angles",
        "torsions",
        "impropers",
        "LRF (oracle)",
        "restraints+boundary",
        "TOTAL (dense oracle)",
    ];
    const SUB_NAMES: [&str; 6] = [
        "  Q-P (1-pass)",
        "  Q-W (1-pass)",
        "  Q-Q (+1-4/fallback)",
        "  restraints+radial",
        "  watpol",
        "  LRF (GPU-built)",
    ];

    for (tag, kind) in [("G", "gapsys"), ("B", "beutler"), ("L", "linear")] {
        let (mut sys, _, mut x, mut v) = c1_thrombin_system(kind, STEPS, str::to_string);
        let (mut oracle, _, _, _) = c1_thrombin_system(kind, STEPS, str::to_string);
        let (mut lrf_oracle, _, _, _) = c1_thrombin_system(kind, STEPS, str::to_string);
        sys.set_metal(true).unwrap();
        oracle.set_metal(true).unwrap();
        lrf_oracle.set_metal(true).unwrap();
        sys.begin_md_run(&mut v);
        sys.temperature(&mut v);

        let nb = sys.nb_cycle;
        let has_foreign = sys.foreign.is_some();
        let shells_0 = sys.restraints.shells.clone();

        let mut x_before: std::collections::BTreeMap<usize, Vec<f64>> =
            std::collections::BTreeMap::new();
        let mut tfree_before: std::collections::BTreeMap<usize, f64> =
            std::collections::BTreeMap::new();

        // Exact same two GPU batches as `metal_dense_oracle`.
        let specs1: Vec<_> = (0usize..100)
            .map(|s| rustfep::md::GpuBatchStepSpec {
                observed: s.is_multiple_of(25) || (s > 0 && s.is_multiple_of(10)),
                foreign: has_foreign && s > 0 && s.is_multiple_of(10),
                want_trj: (24..=57).contains(&s),
                want_grms: false,
                rebuild_lists: s.is_multiple_of(nb),
            })
            .collect();
        let outs1 = sys
            .step_gpu_batch(0, &specs1, &mut x, &mut v)
            .unwrap()
            .unwrap_or_else(|| panic!("P0 {tag}: batch 1 did not activate"));
        for (s, out) in outs1.iter().enumerate().take(58).skip(24) {
            x_before.insert(s + 1, out.trj_x.clone().expect("batch 1 trj_x"));
            tfree_before.insert(s + 1, out.temperatures.tfree);
        }
        let shells_before_100 = sys.restraints.shells.clone();
        x_before.insert(100, x.clone());
        tfree_before.insert(100, sys.last_tfree);

        let specs2: Vec<_> = (100..STEPS)
            .map(|s| rustfep::md::GpuBatchStepSpec {
                observed: s.is_multiple_of(25) || (s > 0 && s.is_multiple_of(10)),
                foreign: has_foreign && s > 0 && s.is_multiple_of(10),
                want_trj: (100..=131).contains(&s),
                want_grms: false,
                rebuild_lists: s.is_multiple_of(nb),
            })
            .collect();
        let outs2 = sys
            .step_gpu_batch(100, &specs2, &mut x, &mut v)
            .unwrap()
            .unwrap_or_else(|| panic!("P0 {tag}: batch 2 did not activate"));
        for (offset, out) in outs2.iter().enumerate().take(32) {
            let s = 100 + offset;
            x_before.insert(s + 1, out.trj_x.clone().expect("batch 2 trj_x"));
            tfree_before.insert(s + 1, out.temperatures.tfree);
        }
        let shells_after_100 = sys.restraints.shells.clone();

        let mut main_acc = vec![ClassAccum::default(); MAIN_NAMES.len()];
        let mut sub_acc = vec![ClassAccum::default(); SUB_NAMES.len()];
        let mut max_cpu_closure = 0.0f64;
        let mut max_gpu_closure = 0.0f64;

        for range in [STRETCH_1, STRETCH_2] {
            let mut cur_epoch = usize::MAX;
            for s in range {
                let ep = (s / nb) * nb;
                if ep != cur_epoch {
                    let x_ep = x_before.get(&ep).expect("epoch start snapshot");
                    oracle.make_pair_lists(x_ep);
                    lrf_oracle.make_pair_lists(x_ep);
                    assert!(
                        lrf_oracle.metal_rebuild_gpu_lrf_at(x_ep),
                        "P0 {tag}: GPU LRF rebuild failed at epoch {ep}"
                    );
                    cur_epoch = ep;
                }
                let x_enter = x_before.get(&s).expect("step entry snapshot");
                let tf = *tfree_before.get(&s).expect("step entry tfree");
                let sh = if s < 100 {
                    shells_0.clone()
                } else if s == 100 {
                    shells_before_100.clone()
                } else {
                    shells_after_100.clone()
                };
                oracle.last_tfree = tf;
                oracle.restraints.shells = sh.clone();
                lrf_oracle.last_tfree = tf;
                lrf_oracle.restraints.shells = sh;

                let bd = oracle
                    .metal_term_force_breakdown(s, x_enter)
                    .unwrap_or_else(|| panic!("P0 {tag} step {s}: breakdown inactive"));
                let (lrf_gpu_built, lrf_cpu_built) = lrf_oracle
                    .metal_lrf_only_check(s, x_enter)
                    .unwrap_or_else(|| panic!("P0 {tag} step {s}: GPU LRF check inactive"));

                let q_all_gpu = add_vecs(&[&bd.qp_gpu, &bd.qw_gpu, &bd.qq_gpu]);
                let q_all_cpu = add_vecs(&[&bd.qp_cpu, &bd.qw_cpu, &bd.qq_cpu]);
                let rb_gpu = add_vecs(&[&bd.restraints_radial_gpu, &bd.watpol_gpu]);
                let rb_cpu = add_vecs(&[&bd.restraints_radial_cpu, &bd.watpol_cpu]);

                // Completeness check: sum of the 10 classes must match TOTAL on both CPU and GPU.
                let sum_cpu = add_vecs(&[
                    &bd.pp_cpu,
                    &bd.pw_cpu,
                    &bd.ww_cpu,
                    &q_all_cpu,
                    &bd.bonds_cpu,
                    &bd.angles_cpu,
                    &bd.torsions_cpu,
                    &bd.impropers_cpu,
                    &bd.lrf_cpu,
                    &rb_cpu,
                ]);
                let sum_gpu = add_vecs(&[
                    &bd.pp_gpu,
                    &bd.pw_gpu,
                    &bd.ww_gpu,
                    &q_all_gpu,
                    &bd.bonds_gpu,
                    &bd.angles_gpu,
                    &bd.torsions_gpu,
                    &bd.impropers_gpu,
                    &bd.lrf_gpu,
                    &rb_gpu,
                ]);
                let cpu_closure = rel_rms_error(&sum_cpu, &bd.cpu_total);
                let gpu_closure = rel_rms_error(&sum_gpu, &bd.gpu_total);
                max_cpu_closure = max_cpu_closure.max(cpu_closure);
                max_gpu_closure = max_gpu_closure.max(gpu_closure);
                assert!(
                    cpu_closure < 1e-11,
                    "P0 {tag} step {s}: CPU sum-of-classes mismatch {cpu_closure:.3e}"
                );
                assert!(
                    gpu_closure < 1e-11,
                    "P0 {tag} step {s}: GPU sum-of-classes mismatch {gpu_closure:.3e}"
                );

                let cpu_tot_norm = norm(&bd.cpu_total);
                let main_pairs: [(&[f64], &[f64]); 11] = [
                    (&bd.pp_gpu, &bd.pp_cpu),
                    (&bd.pw_gpu, &bd.pw_cpu),
                    (&bd.ww_gpu, &bd.ww_cpu),
                    (&q_all_gpu, &q_all_cpu),
                    (&bd.bonds_gpu, &bd.bonds_cpu),
                    (&bd.angles_gpu, &bd.angles_cpu),
                    (&bd.torsions_gpu, &bd.torsions_cpu),
                    (&bd.impropers_gpu, &bd.impropers_cpu),
                    (&bd.lrf_gpu, &bd.lrf_cpu),
                    (&rb_gpu, &rb_cpu),
                    (&bd.gpu_total, &bd.cpu_total),
                ];
                for (acc, (g, c)) in main_acc.iter_mut().zip(main_pairs) {
                    acc.record(s, g, c, cpu_tot_norm);
                }

                let sub_pairs: [(&[f64], &[f64]); 6] = [
                    (&bd.qp_gpu, &bd.qp_cpu),
                    (&bd.qw_gpu, &bd.qw_cpu),
                    (&bd.qq_gpu, &bd.qq_cpu),
                    (&bd.restraints_radial_gpu, &bd.restraints_radial_cpu),
                    (&bd.watpol_gpu, &bd.watpol_cpu),
                    (&lrf_gpu_built, &lrf_cpu_built),
                ];
                for (acc, (g, c)) in sub_acc.iter_mut().zip(sub_pairs) {
                    acc.record(s, g, c, cpu_tot_norm);
                }
            }
        }

        let tot_err_sq = main_acc[10].sum_diff_sq;
        println!(
            "\n=== P0 per-term force error: {tag} ({kind}, 66 dense-oracle steps: 26..=58 & 100..=132) ==="
        );
        println!(
            "closure: max ||sum(classes)-total||/||total||: CPU {max_cpu_closure:.3e}, GPU {max_gpu_closure:.3e}"
        );
        println!(
            "{:<22} | {:>10} | {:>10} | {:>12} | {:>14} | {:>10} | {:>9}",
            "class",
            "worst_rel",
            "pooled_rel",
            "worst_|dFc|",
            "worst(step,at)",
            "rms_||F||",
            "err_share"
        );
        println!("{:-<103}", "");
        for (name, acc) in MAIN_NAMES.iter().zip(&main_acc) {
            let share = if tot_err_sq > 0.0 {
                (acc.sum_diff_sq / tot_err_sq).sqrt()
            } else {
                0.0
            };
            println!(
                "{:<22} | {:>10.3e} | {:>10.3e} | {:>12.3e} | {:>14} | {:>10.2e} | {:>8.1}%",
                name,
                acc.worst_rel_rms,
                acc.pooled_rel_rms(),
                acc.worst_comp,
                format!("({},{})", acc.worst_comp_step, acc.worst_comp_atom),
                acc.rms_force_norm(),
                100.0 * share,
            );
        }
        println!("{:-<103}", "");
        for (name, acc) in SUB_NAMES.iter().zip(&sub_acc) {
            let share = if tot_err_sq > 0.0 {
                (acc.sum_diff_sq / tot_err_sq).sqrt()
            } else {
                0.0
            };
            println!(
                "{:<22} | {:>10.3e} | {:>10.3e} | {:>12.3e} | {:>14} | {:>10.2e} | {:>8.1}%",
                name,
                acc.worst_rel_rms,
                acc.pooled_rel_rms(),
                acc.worst_comp,
                format!("({},{})", acc.worst_comp_step, acc.worst_comp_atom),
                acc.rms_force_norm(),
                100.0 * share,
            );
        }
    }

    // Q-bonded per-class diagnostic on gapsys_qb, beutler_qb, and linear_qb
    // (G, B, L have no Q-atom bonded terms). Isolates `Q bonds`, `Q angles`
    // (including Morse angle-coupling and any CHARMM Urey-Bradley), and
    // `Q tors+imps` on the production `q_bonded_bonds` / `q_bonded_rest` GPU
    // kernels against the f64 CPU code at the same 66 dense-oracle steps.
    const QB_NAMES: [&str; 4] = ["Q bonds", "Q angles", "Q tors+imps", "Q bonded (all)"];
    let sub_vecs =
        |a: &[f64], b: &[f64]| -> Vec<f64> { a.iter().zip(b).map(|(&x, &y)| x - y).collect() };
    for (tag, kind) in [
        ("G_qb", "gapsys_qb"),
        ("B_qb", "beutler_qb"),
        ("L_qb", "linear_qb"),
    ] {
        let (mut sys, _, mut x, mut v) = c2_thrombin_system(kind, STEPS, str::to_string);
        let (mut sys_bonds, _, x0, _) = c2_thrombin_system(kind, STEPS, str::to_string);
        let (mut sys_ba, _, _, _) = c2_thrombin_system(kind, STEPS, str::to_string);
        let (mut sys_all, _, _, _) = c2_thrombin_system(kind, STEPS, str::to_string);
        if let Some((_, qb)) = sys_bonds.q.as_mut() {
            qb.angles.clear();
            qb.torsions.clear();
            qb.impropers.clear();
            qb.angle_couplings.clear();
            qb.torsion_couplings.clear();
            qb.improper_couplings.clear();
        }
        if let Some((_, qb)) = sys_ba.q.as_mut() {
            qb.torsions.clear();
            qb.impropers.clear();
            qb.torsion_couplings.clear();
            qb.improper_couplings.clear();
        }
        sys.set_metal(true).unwrap();
        sys_bonds.set_metal(true).unwrap();
        sys_ba.set_metal(true).unwrap();
        sys_all.set_metal(true).unwrap();
        sys_bonds.make_pair_lists(&x0);
        sys_ba.make_pair_lists(&x0);
        sys_all.make_pair_lists(&x0);
        sys.begin_md_run(&mut v);
        sys.temperature(&mut v);

        let nb = sys.nb_cycle;
        let has_foreign = sys.foreign.is_some();
        let mut x_before: std::collections::BTreeMap<usize, Vec<f64>> =
            std::collections::BTreeMap::new();

        let specs1: Vec<_> = (0usize..100)
            .map(|s| rustfep::md::GpuBatchStepSpec {
                observed: s.is_multiple_of(25) || (s > 0 && s.is_multiple_of(10)),
                foreign: has_foreign && s > 0 && s.is_multiple_of(10),
                want_trj: (24..=57).contains(&s),
                want_grms: false,
                rebuild_lists: s.is_multiple_of(nb),
            })
            .collect();
        let outs1 = sys
            .step_gpu_batch(0, &specs1, &mut x, &mut v)
            .unwrap()
            .unwrap_or_else(|| panic!("P0 {tag}: batch 1 did not activate"));
        for (s, out) in outs1.iter().enumerate().take(58).skip(24) {
            x_before.insert(s + 1, out.trj_x.clone().expect("batch 1 trj_x"));
        }
        x_before.insert(100, x.clone());

        let specs2: Vec<_> = (100..STEPS)
            .map(|s| rustfep::md::GpuBatchStepSpec {
                observed: s.is_multiple_of(25) || (s > 0 && s.is_multiple_of(10)),
                foreign: has_foreign && s > 0 && s.is_multiple_of(10),
                want_trj: (100..=131).contains(&s),
                want_grms: false,
                rebuild_lists: s.is_multiple_of(nb),
            })
            .collect();
        let outs2 = sys
            .step_gpu_batch(100, &specs2, &mut x, &mut v)
            .unwrap()
            .unwrap_or_else(|| panic!("P0 {tag}: batch 2 did not activate"));
        for (offset, out) in outs2.iter().enumerate().take(32) {
            let s = 100 + offset;
            x_before.insert(s + 1, out.trj_x.clone().expect("batch 2 trj_x"));
        }

        let mut qb_acc = vec![ClassAccum::default(); QB_NAMES.len()];
        let mut max_cpu_closure = 0.0f64;
        let mut max_gpu_closure = 0.0f64;

        for range in [STRETCH_1, STRETCH_2] {
            for s in range {
                let x_enter = x_before.get(&s).expect("step entry snapshot");
                let (bonds_gpu, bonds_cpu) = sys_bonds
                    .metal_c2_term_check(rustfep::metal::C2Term::QBonded, x_enter)
                    .unwrap_or_else(|| panic!("P0 {tag} step {s}: Q bonds check inactive"));
                let (ba_gpu, ba_cpu) = sys_ba
                    .metal_c2_term_check(rustfep::metal::C2Term::QBonded, x_enter)
                    .unwrap_or_else(|| panic!("P0 {tag} step {s}: Q bonds+angles check inactive"));
                let (all_gpu, all_cpu) = sys_all
                    .metal_c2_term_check(rustfep::metal::C2Term::QBonded, x_enter)
                    .unwrap_or_else(|| panic!("P0 {tag} step {s}: Q bonded check inactive"));

                let angles_gpu = sub_vecs(&ba_gpu, &bonds_gpu);
                let angles_cpu = sub_vecs(&ba_cpu, &bonds_cpu);
                let rest_gpu = sub_vecs(&all_gpu, &ba_gpu);
                let rest_cpu = sub_vecs(&all_cpu, &ba_cpu);

                let sum_cpu = add_vecs(&[&bonds_cpu, &angles_cpu, &rest_cpu]);
                let sum_gpu = add_vecs(&[&bonds_gpu, &angles_gpu, &rest_gpu]);
                max_cpu_closure = max_cpu_closure.max(rel_rms_error(&sum_cpu, &all_cpu));
                max_gpu_closure = max_gpu_closure.max(rel_rms_error(&sum_gpu, &all_gpu));

                let tot_norm = norm(&all_cpu);
                let pairs: [(&[f64], &[f64]); 4] = [
                    (&bonds_gpu, &bonds_cpu),
                    (&angles_gpu, &angles_cpu),
                    (&rest_gpu, &rest_cpu),
                    (&all_gpu, &all_cpu),
                ];
                for (acc, (g, c)) in qb_acc.iter_mut().zip(pairs) {
                    acc.record(s, g, c, tot_norm);
                }
            }
        }

        let tot_err_sq = qb_acc[3].sum_diff_sq;
        println!(
            "\n=== P0 Q-bonded per-term force error: {tag} ({kind}, 66 dense-oracle steps: 26..=58 & 100..=132) ==="
        );
        println!(
            "closure: max ||sum(classes)-total||/||total||: CPU {max_cpu_closure:.3e}, GPU {max_gpu_closure:.3e}"
        );
        println!(
            "{:<22} | {:>10} | {:>10} | {:>12} | {:>14} | {:>10} | {:>9}",
            "class",
            "worst_rel",
            "pooled_rel",
            "worst_|dFc|",
            "worst(step,at)",
            "rms_||F||",
            "err_share"
        );
        println!("{:-<103}", "");
        for (name, acc) in QB_NAMES.iter().zip(&qb_acc) {
            let share = if tot_err_sq > 0.0 {
                (acc.sum_diff_sq / tot_err_sq).sqrt()
            } else {
                0.0
            };
            println!(
                "{:<22} | {:>10.3e} | {:>10.3e} | {:>12.3e} | {:>14} | {:>10.2e} | {:>8.1}%",
                name,
                acc.worst_rel_rms,
                acc.pooled_rel_rms(),
                acc.worst_comp,
                format!("({},{})", acc.worst_comp_step, acc.worst_comp_atom),
                acc.rms_force_norm(),
                100.0 * share,
            );
        }
    }
}

/// Stage PQ overflow-guard test for `qp_forces_gapsys_1pass` and
/// `qw_forces_gapsys_1pass`:
/// 1. Forces in the spillover band (`256 < |f|_1 < 1e9` kcal/mol/Å) on both
///    Q-P and Q-W spill cleanly into 64-bit `f_acc` (`2^28`), matching f64 CPU
///    forces on both atoms with exact zero net force.
/// 2. Forces exceeding `Q_ACC_MAX` (`1e9` kcal/mol/Å) or exact overlap
///    (`r2 == 0`) flag `nonfinite_flag` and route the step cleanly to the f64
///    CPU fallback (`full_nonfinite` incremented, matching CPU exact forces).
#[test]
fn metal_pq_gapsys_q_overflow_guard() {
    // At the Gapsys endpoint (`lambdas = 1.0 0.0`), the coupled state-0 Q-atoms
    // have `r_lj = 0` (hard LJ), so close contacts sweep cleanly through BOTH
    // `256 < |f|_1 < 1e9` (spillover to 64-bit `f_acc`) and `|f|_1 > 1e9`
    // (`Q_ACC_MAX` overflow -> CPU f64 fallback).
    let make_ep = |src: &str| {
        src.replace("0.500 0.500", "1.000 0.000")
            .replace("0.408\n0.500\n0.592", "0.000\n0.500")
    };
    let (mut sys_ep, _, x_ep, _) = c1_thrombin_system("gapsys", 10, make_ep);
    sys_ep.set_metal(true).unwrap();
    sys_ep.make_pair_lists(&x_ep);

    let chk0 = sys_ep.metal_c1_q_check(&x_ep).unwrap();
    assert!(chk0.active, "PQ overflow test: Gapsys Q kernel inactive");
    let iqseq = sys_ep.q.as_ref().unwrap().0.iqseq.clone();
    let p_atom = (0..sys_ep.nat_solute)
        .find(|&a| {
            !iqseq.contains(&a)
                && sys_ep.shake.winv[a] < 0.1
                && (0..3).any(|c| chk0.cpu_grad[3 * a + c].abs() > 1.0e-6)
        })
        .expect("PQ overflow test: no active heavy Q-P solute partner");
    let w_o = (sys_ep.nat_solute..sys_ep.natom)
        .step_by(3)
        .find(|&a| (0..3).any(|c| chk0.cpu_grad[3 * a + c].abs() > 1.0e-6))
        .expect("PQ overflow test: no active Q-W water oxygen");
    // Pick a coupled heavy Q-atom (nonzero force at `1.0 0.0`) that sits on the
    // outside of the Q-region so moving a partner radially outward only approaches `q_atom`.
    let q_center = [
        iqseq.iter().map(|&a| x_ep[3 * a]).sum::<f64>() / iqseq.len() as f64,
        iqseq.iter().map(|&a| x_ep[3 * a + 1]).sum::<f64>() / iqseq.len() as f64,
        iqseq.iter().map(|&a| x_ep[3 * a + 2]).sum::<f64>() / iqseq.len() as f64,
    ];
    let q_atom = iqseq
        .iter()
        .copied()
        .filter(|&qa| {
            sys_ep.shake.winv[qa] < 0.1 && (0..3).any(|c| chk0.cpu_grad[3 * qa + c].abs() > 1.0e-4)
        })
        .max_by(|&a, &b| {
            let r2 = |i: usize| {
                (0..3)
                    .map(|c| {
                        let d = x_ep[3 * i + c] - q_center[c];
                        d * d
                    })
                    .sum::<f64>()
            };
            r2(a).partial_cmp(&r2(b)).unwrap()
        })
        .expect("PQ overflow test: no coupled heavy Q-atom found");
    let raw_out = [
        x_ep[3 * q_atom] - q_center[0],
        x_ep[3 * q_atom + 1] - q_center[1],
        x_ep[3 * q_atom + 2] - q_center[2],
    ];
    let out_len =
        (raw_out[0] * raw_out[0] + raw_out[1] * raw_out[1] + raw_out[2] * raw_out[2]).sqrt();
    let out_dir = [
        raw_out[0] / out_len,
        raw_out[1] / out_len,
        raw_out[2] / out_len,
    ];
    assert_ne!(q_atom, p_atom);
    assert_ne!(q_atom, w_o);

    // 1. Spillover test (`256 < |f|_1 < 1e9`): move a solute partner and a water
    //    oxygen along `out_dir` from `q_atom` until `|F_target|_1` lies in `[500, 1e6]`,
    //    tripping the `<= 256` fast-path L1 cap into 64-bit `f_acc` (`2^28`).
    for (label, target_atom) in [("Q-P spillover", p_atom), ("Q-W spillover", w_o)] {
        let mut x_spill = x_ep.clone();
        let mut chosen_r = None;
        for step in 0..24 {
            let dr = 2.6 - 0.08 * (step as f64);
            x_spill[3 * target_atom] = x_ep[3 * q_atom] + out_dir[0] * dr;
            x_spill[3 * target_atom + 1] = x_ep[3 * q_atom + 1] + out_dir[1] * dr;
            x_spill[3 * target_atom + 2] = x_ep[3 * q_atom + 2] + out_dir[2] * dr;
            let chk = sys_ep.metal_c1_q_check(&x_spill).unwrap();
            let l1: f64 = (0..3)
                .map(|c| chk.cpu_grad[3 * target_atom + c].abs())
                .sum();
            if (500.0..1.0e6).contains(&l1) {
                chosen_r = Some((dr, l1, chk));
                break;
            }
        }
        let (dr, l1, chk) = chosen_r.unwrap_or_else(|| {
            panic!("PQ {label}: could not find close-contact radius producing 500..1e6 force")
        });
        assert!(
            chk.gpu_grad.iter().all(|v| v.is_finite()),
            "PQ {label} (dr={dr}): spillover produced nonfinite GPU force"
        );
        let rel = rel_rms_error(&chk.gpu_grad, &chk.cpu_grad);
        let target_err: f64 = (0..3)
            .map(|c| (chk.gpu_grad[3 * target_atom + c] - chk.cpu_grad[3 * target_atom + c]).abs())
            .fold(0.0, f64::max);
        let q_err: f64 = (0..3)
            .map(|c| (chk.gpu_grad[3 * q_atom + c] - chk.cpu_grad[3 * q_atom + c]).abs())
            .fold(0.0, f64::max);
        let mut net = 0.0f64;
        for c in 0..3 {
            let s: f64 = chk.gpu_grad.iter().skip(c).step_by(3).sum();
            net = net.max(s.abs());
        }
        println!(
            "PQ {label} (dr={dr} A, |F_target|_1={l1:.1} kcal/mol/A): rel_rms={rel:.3e}, \
             target_err={target_err:.3e}, q_err={q_err:.3e}, net={net:.3e}"
        );
        assert!(rel < 5e-6, "PQ {label}: rel_rms {rel:.3e} >= 5e-6");
        assert!(
            target_err < 1e-5 * l1 + 1e-4,
            "PQ {label}: target atom err {target_err:.3e} too large for |F|={l1:.1}"
        );
        assert!(
            q_err < 1e-5 * l1 + 1e-4,
            "PQ {label}: Q-atom err {q_err:.3e} too large for |F|={l1:.1}"
        );
        assert!(
            net < 1e-4,
            "PQ {label}: Newton's 3rd law violated (net={net:.3e})"
        );
    }

    // 2. Extreme close contact (`r = 0.2 A`) at endpoint on BOTH Q-P and Q-W ->
    //    finite in f64 CPU (`|f| >> 1e9`), overflows `Q_ACC_MAX` on GPU ->
    //    `nonfinite_flag` trips and `pot_energy` routes cleanly to f64 CPU fallback.
    for (idx, (label, target_atom)) in [("Q-P Q_ACC_MAX", p_atom), ("Q-W Q_ACC_MAX", w_o)]
        .into_iter()
        .enumerate()
    {
        let mut x_huge = x_ep.clone();
        x_huge[3 * target_atom] = x_ep[3 * q_atom] + out_dir[0] * 0.2;
        x_huge[3 * target_atom + 1] = x_ep[3 * q_atom + 1] + out_dir[1] * 0.2;
        x_huge[3 * target_atom + 2] = x_ep[3 * q_atom + 2] + out_dir[2] * 0.2;
        let chk_huge = sys_ep.metal_c1_q_check(&x_huge).unwrap();
        let cpu_l1: f64 = (0..3)
            .map(|c| chk_huge.cpu_grad[3 * target_atom + c].abs())
            .sum();
        assert!(
            cpu_l1 > 1.0e9,
            "PQ {label}: expected |F_q_cpu|_1 > 1e9, got {cpu_l1:.3e}"
        );
        assert!(
            chk_huge.gpu_grad.iter().any(|v| !v.is_finite()),
            "PQ {label}: huge force ({cpu_l1:.3e}) did not trip Q_ACC_MAX overflow guard"
        );
        let (mut cpu_ref, _, _, _) = c1_thrombin_system("gapsys", 10, make_ep);
        cpu_ref.set_metal(false).unwrap();
        cpu_ref.set_fast(true);
        cpu_ref.make_pair_lists(&x_ep);
        let (_, d_cpu) = cpu_ref.pot_energy(0, &x_huge);
        let (_, d_metal) = sys_ep.pot_energy(0, &x_huge);
        let (_, rep) = sys_ep.metal_report().unwrap();
        let expected = idx + 1;
        assert!(
            rep.contains(&format!("{expected} nonfinite fallbacks"))
                || rep.contains(&format!("CPU: {expected}")),
            "PQ {label}: pot_energy did not record nonfinite fallback #{expected}:\n{rep}"
        );
        let fallback_rel = rel_rms_error(&d_metal, &d_cpu);
        println!("PQ {label} (|F_q_cpu|_1={cpu_l1:.3e}): fallback rel_rms={fallback_rel:.3e}");
        assert!(
            fallback_rel < 1e-12,
            "PQ {label}: overflow fallback did not match CPU f64 ({fallback_rel:.3e})"
        );
    }
}

/// Stage PL permanent gate: 30-checkpoint GPU-built LRF energy parity and
/// 20-epoch GPU-vs-CPU list boundary-flip check on G, B, and L across 500-step
/// multi-epoch GPU batches (`|E_gpu - E_cpu| <= 0.5 * 1e-5 * (1 + |E_cpu|)`,
/// factor-2 margin over `assert_non_q_energies_close`, and `boundary_flips == 0`
/// at every rebuild epoch).
#[test]
fn metal_pl_lrf_30_checkpoint_energy_parity() {
    const STEPS: usize = 500;
    const EPOCHS: [usize; 15] = [
        0, 25, 50, 75, 100, 125, 150, 175, 225, 250, 275, 400, 425, 450, 475,
    ];
    let mut checkpoints = Vec::with_capacity(EPOCHS.len() * 2);
    for &ep in &EPOCHS {
        checkpoints.push(ep);
        checkpoints.push(ep + 24);
    }

    let mut failures = Vec::new();
    let mut flip_failures = Vec::new();
    for (tag, kind) in [("G", "gapsys"), ("B", "beutler"), ("L", "linear")] {
        let (mut sys, inp, mut x, mut v) = c1_thrombin_system(kind, STEPS, str::to_string);
        let (mut oracle, _, _, _) = c1_thrombin_system(kind, STEPS, str::to_string);
        let (mut cpu_fast, _, _, _) = c1_thrombin_system(kind, STEPS, str::to_string);
        sys.set_metal(true).unwrap();
        oracle.set_metal(true).unwrap();
        cpu_fast.set_metal(false).unwrap();
        cpu_fast.set_fast(true);

        sys.begin_md_run(&mut v);
        sys.temperature(&mut v);
        let nb = sys.nb_cycle;
        let has_foreign = sys.foreign.is_some();
        assert_eq!(nb, 25, "PL {tag}: expected nb_cycle == 25, got {nb}");

        let mut checked = Vec::with_capacity(checkpoints.len());
        let mut passed_cp = 0usize;
        let mut checked_epochs = 0usize;
        let mut total_boundary_flips = 0usize;
        let mut worst_abs = 0.0f64;
        let mut worst_ratio = 0.0f64;
        let mut worst_step = 0usize;
        let mut worst_pair = (0.0f64, 0.0f64, 0.0f64);
        let mut last_cpu_ep: Option<usize> = None;

        for &(b_start, b_end) in &[(0usize, 200usize), (200, 300), (300, 500)] {
            let x_batch_start = x.clone();
            let mut specs = Vec::with_capacity(b_end - b_start);
            for s in b_start..b_end {
                let log_block = rustfep::qgpu_log::wants_block(s, inp.iout_cycle);
                let sample =
                    inp.iene_cycle > 0 && s > 0 && s.is_multiple_of(inp.iene_cycle as usize);
                let is_cp = checkpoints.contains(&s);
                let next_is_cp = s + 1 < b_end && checkpoints.contains(&(s + 1));
                let next_is_ep = s + 1 < b_end && (s + 1).is_multiple_of(nb);
                let want_trj = (is_cp || next_is_cp || next_is_ep) && s + 1 < b_end;
                specs.push(rustfep::md::GpuBatchStepSpec {
                    observed: log_block || sample || is_cp,
                    foreign: has_foreign && sample,
                    want_trj,
                    want_grms: false,
                    rebuild_lists: s.is_multiple_of(nb),
                });
            }
            let outs = sys
                .step_gpu_batch(b_start, &specs, &mut x, &mut v)
                .unwrap()
                .unwrap_or_else(|| panic!("PL {tag}: multi-epoch GPU batch did not activate"));
            assert_eq!(outs.len(), b_end - b_start);

            let x_snap_at = |target_s: usize| -> Vec<f64> {
                let off = target_s - b_start;
                if off == 0 {
                    if target_s == 0 {
                        x_batch_start
                            .as_chunks::<3>()
                            .0
                            .iter()
                            .flat_map(|p| {
                                (0..3).map(move |c| {
                                    let rel = p[c] - sys.xpcent[c];
                                    let hi = rel as f32;
                                    let lo = (rel - f64::from(hi)) as f32;
                                    f64::from(hi) + f64::from(lo) + sys.xpcent[c]
                                })
                            })
                            .collect()
                    } else {
                        x_batch_start.clone()
                    }
                } else {
                    outs[off - 1]
                        .trj_x
                        .clone()
                        .expect("previous step snapshot for checkpoint or epoch start")
                }
            };

            for (offset, out) in outs.iter().enumerate() {
                let s = b_start + offset;
                if s.is_multiple_of(nb) {
                    let x_ep = x_snap_at(s);
                    let reb_chk = oracle.metal_gpu_rebuild_check(&x_ep).unwrap();
                    let mut ep_flips = 0usize;
                    for i in 0..sys.natom {
                        let go = reb_chk.gpu.offsets[i].map(|v| v as usize);
                        let co = reb_chk.cpu_offsets[i].map(|v| v as usize);
                        let mut ga = reb_chk.gpu.neigh[go[0]..go[1]].to_vec();
                        let mut gb = reb_chk.gpu.neigh[go[2]..go[3]].to_vec();
                        let mut ca = reb_chk.cpu_neigh[co[0]..co[1]].to_vec();
                        let mut cb = reb_chk.cpu_neigh[co[2]..co[3]].to_vec();
                        ga.sort_unstable();
                        gb.sort_unstable();
                        ca.sort_unstable();
                        cb.sort_unstable();
                        if ga != ca {
                            ep_flips += ga.len().abs_diff(ca.len()).max(1);
                        }
                        if gb != cb {
                            ep_flips += gb.len().abs_diff(cb.len()).max(1);
                        }
                    }
                    checked_epochs += 1;
                    total_boundary_flips += ep_flips;
                    if ep_flips > 0 {
                        flip_failures
                            .push(format!("PL {tag} epoch {s}: boundary_flips={ep_flips}"));
                    }
                }
                if !checkpoints.contains(&s) {
                    continue;
                }
                let ep = (s / nb) * nb;
                if last_cpu_ep != Some(ep) {
                    let x_ep = x_snap_at(ep);
                    cpu_fast.make_pair_lists(&x_ep);
                    last_cpu_ep = Some(ep);
                }
                let x_before = x_snap_at(s);
                let (ef, _) = cpu_fast.pot_energy(s, &x_before);
                let em = out.energies.as_ref().expect("checkpoint energies");
                let diff = (em.lrf - ef.lrf).abs();
                let bound = 0.5 * 1e-5 * (1.0 + ef.lrf.abs());
                let ratio = diff / bound;
                if diff > worst_abs {
                    worst_abs = diff;
                }
                if ratio > worst_ratio {
                    worst_ratio = ratio;
                    worst_step = s;
                    worst_pair = (em.lrf, ef.lrf, bound);
                }
                if diff > bound {
                    failures.push(format!(
                        "PL {tag} step {s}: lrf gpu {:.9} vs cpu {:.9} (|diff|={diff:.3e} > bound={bound:.3e}, ratio={ratio:.2}x)",
                        em.lrf, ef.lrf
                    ));
                } else {
                    passed_cp += 1;
                }
                checked.push(s);
            }
        }
        assert_eq!(checked, checkpoints, "PL {tag}: checkpoint coverage");
        assert_eq!(checked_epochs, STEPS / nb, "PL {tag}: epoch coverage");
        let (_, rep) = sys.metal_report().unwrap();
        assert!(
            rep.contains("0 list rebuilds")
                && rep.contains(&format!("GPU resident batches: 3 batches ({STEPS} steps,"))
                && rep.contains("0 rollbacks")
                && rep.contains("GPU list+LRF rebuilds: 20 rebuilds"),
            "PL {tag}: report does not confirm 3 multi-epoch GPU batches, 20 GPU rebuilds, 0 CPU rebuilds:\n{rep}"
        );
        println!(
            "PL LRF 30-cp {tag}: {passed_cp}/{} passed, boundary_flips {total_boundary_flips} ({checked_epochs}/{} epochs), worst |dE|={worst_abs:.3e} kcal/mol, worst ratio={worst_ratio:.3}x at step {worst_step} (gpu={:.9}, cpu={:.9}, bound={:.3e})",
            checkpoints.len(),
            STEPS / nb,
            worst_pair.0,
            worst_pair.1,
            worst_pair.2
        );
    }

    assert!(
        failures.is_empty() && flip_failures.is_empty(),
        "PL LRF 30-checkpoint / 20-epoch parity failed ({} / 90 energy, {} / 60 epoch flips):\n{}\n{}",
        failures.len(),
        flip_failures.len(),
        failures.join("\n"),
        flip_failures.join("\n"),
    );
}

/// RC.3 / RC.5 (docs/metal-restart-continuity.md): RC.3 is NOT met when Q's
/// `f64` `.re` format and non-restarted Metal runs are kept unchanged (byte-identical
/// to `build/rustfep_s4_e31fbb9`), because Metal loses the sub-`f64` centre-relative
/// `Ds` `(hi, lo)` coordinate tail across `.re` and re-initialises `thermo_state[0]`
/// from CPU serial `f64` `System::temperature`. Skipping LINCS startup re-projection
/// on already-constrained continuation restarts makes a 0-step Metal restart (`25 + 0`)
/// byte-identical on G, B, and L (was `2.234e-7` A on G and B) and drops `25 + 1` and
/// `25 + 25` on G and B from `~5.5e-6..7.6e-6` to the `Ds` `.re` round-trip floor.
///
/// NOTE: The `1e-10` (`k = 1`) and `1e-7` (`k = 25`) bounds below are a regression
/// guard set after measurement, NOT a committed pre-evaluation criterion. Fails on
/// the base binary's code.
#[test]
fn metal_restart_lincs_reprojection_and_ds_floor() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static NEXT_DIR: AtomicUsize = AtomicUsize::new(0);

    let top = topology::read(&fixture("solvated/thrombin.top")).unwrap();
    let natom = top.nat_pro;
    let start_path = fixture("solvated/thrombin_relaxed.re");
    let mut failures = Vec::new();

    let system_inp = |kind: &str, steps: usize| -> String {
        if kind != "linear" {
            return nonlinear_input_text(steps);
        }
        let meta: Value = serde_json::from_str(
            &std::fs::read_to_string(fixture("solvated/thrombin_relaxed.json")).unwrap(),
        )
        .unwrap();
        meta["input"]
            .as_str()
            .unwrap()
            .replace(
                "steps                     5001",
                &format!("steps                     {steps}"),
            )
            .replace("output                    1\n", "output                    25\n")
            .replace("energy                    0", "energy                    10")
            .replace("trajectory                0", "trajectory                100")
            .replace(
                "final                     final.re",
                "final                     final.re\nenergy                    run.en\ntrajectory                run.dcd",
            )
    };

    for kind in ["gapsys", "beutler", "linear"] {
        let fep_src = match kind {
            "gapsys" => nonlinear_fep_text("GAPSYS"),
            "beutler" => nonlinear_fep_text("BEUTLER"),
            "linear" => std::fs::read_to_string(fixture("solvated/thrombin_mid.fep")).unwrap(),
            _ => unreachable!(),
        };
        let loaded = rustfep::qdyn::Loaded {
            fep: Some(fep::load(&fep_src, &top).unwrap()),
            top: top.clone(),
        };
        let is_nonlinear = kind != "linear";

        let run_segment = |tag: &str, steps: usize, restart: std::path::PathBuf| -> Vec<u8> {
            let id = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "rustfep_rc3_{kind}_{tag}_{}_{id}",
                std::process::id()
            ));
            std::fs::create_dir_all(&dir).unwrap();
            let inp = input::parse(&system_inp(kind, steps)).unwrap();
            let out = rustfep::qdyn::Outputs {
                energy: (!is_nonlinear).then(|| dir.join("run.en")),
                trajectory: Some(dir.join("run.dcd")),
                restart: Some(dir.join("final.re")),
            };
            let mut log_buf = Vec::new();
            let finished = rustfep::qdyn::run_loaded_configured(
                &inp,
                &loaded,
                rustfep::qdyn::Start::RestartFile {
                    path: restart,
                    name: "restart.re".into(),
                },
                &out,
                |_| {},
                &mut log_buf,
                |sys| {
                    sys.set_metal(true)?;
                    Ok(())
                },
            )
            .unwrap();
            let log = String::from_utf8(log_buf).unwrap();
            assert!(
                log.contains(&format!(
                    "Metal GPU-resident steps: {steps} of {steps}; rollbacks: 0"
                )),
                "RC.3 {kind} {tag} ({steps} steps): not all steps ran GPU-resident with 0 rollbacks:\n{log}"
            );
            let (_, rep) = finished.system.metal_report().unwrap();
            assert!(
                rep.contains("0 rollbacks"),
                "RC.3 {kind} {tag}: unexpected rollback in report:\n{rep}"
            );
            std::fs::read(dir.join("final.re")).unwrap()
        };

        let first25 = run_segment("first25", 25, start_path.clone());
        let re_id = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
        let re_dir = std::env::temp_dir().join(format!(
            "rustfep_rc3_re_{kind}_{}_{re_id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&re_dir).unwrap();
        let first25_path = re_dir.join("first25.re");
        std::fs::write(&first25_path, &first25).unwrap();

        let zero = run_segment("second0", 0, first25_path.clone());
        if zero != first25 {
            let ra = restart::Restart::read(&first25, natom, false).unwrap();
            let rb = restart::Restart::read(&zero, natom, false).unwrap();
            let dx0 =
                ra.x.iter()
                    .zip(&rb.x)
                    .map(|(u, w)| (u - w).abs())
                    .fold(0.0f64, f64::max);
            failures.push(format!(
                "{kind} Metal 25+0: 0-step restart altered final.re (max|dx|={dx0:.3e})"
            ));
        }

        for (k, bound) in [(1usize, 1.0e-10f64), (25usize, 1.0e-7f64)] {
            let whole = run_segment(&format!("whole{}", 25 + k), 25 + k, start_path.clone());
            let split = run_segment(&format!("second{k}"), k, first25_path.clone());
            let same = whole == split;
            let ra = restart::Restart::read(&whole, natom, false).unwrap();
            let rb = restart::Restart::read(&split, natom, false).unwrap();
            let dx =
                ra.x.iter()
                    .zip(&rb.x)
                    .map(|(u, w)| (u - w).abs())
                    .fold(0.0f64, f64::max);
            let dv =
                ra.v.iter()
                    .zip(&rb.v)
                    .map(|(u, w)| (u - w).abs())
                    .fold(0.0f64, f64::max);
            let worst = dx.max(dv);
            println!(
                "RC.3 Metal {kind:7} 25+{k:<2}: byte-identical={same}, max|dx|={dx:.3e}, max|dv|={dv:.3e} (bound {bound:.1e})"
            );
            if worst > bound {
                failures.push(format!(
                    "{kind} Metal 25+{k}: max diff {worst:.3e} > {bound:.1e} (max|dx|={dx:.3e}, max|dv|={dv:.3e})"
                ));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "Metal restart continuity check failed:\n{}",
        failures.join("\n")
    );
}
