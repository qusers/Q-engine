//! Nonlinear soft-core (Gapsys, Beutler) together with Q dev constraint
//! rules (strict SHAKE, LINCS, SETTLE), criteria SC2–SC10 of
//! docs/softcore-constraints.md, against Q `feature/softcore-charge-changing`
//! `998f7498a4` (which contains Q dev `74f4739c`); fixtures from
//! scripts/reference/softcore_constraint_cases.py in
//! reference/system/softcore-constraints/.
//!
//! Default: echo (SC2), static terms (SC3), finite differences (SC5), one
//! window per constraint set and the restarts (SC4, SC6), rule selection
//! (SC9) and the merge points (SC10). `--ignored` (release): every case.

use rustfep::constraints::Constraints;
use rustfep::input::{self, ConstraintAlgorithm};
use rustfep::md::System;
use rustfep::qdyn::{self, Outputs, Start};
use rustfep::reference::fixture;
use rustfep::restart::Restart;
use rustfep::{fep, topology};
use serde_json::Value;
use std::path::{Path, PathBuf};

#[path = "support/foreign_table.rs"]
mod foreign_table;

/// Collect the energy-table frames in the summary.
fn collect() -> qdyn::Options {
    qdyn::Options {
        energy_table: true,
        ..Default::default()
    }
}

const DIR: &str = "softcore-constraints";
const METHODS: [&str; 2] = ["gapsys", "beutler"];
const SETS: [&str; 4] = ["shake", "lincs", "settle", "lincs_settle"];
const WINDOWS: [&str; 5] = ["l000", "l025", "l050", "l075", "l100"];

fn cases() -> Value {
    serde_json::from_str(&std::fs::read_to_string(fixture(&format!("{DIR}/cases.json"))).unwrap())
        .unwrap()
}

fn text(case: &str, file: &str) -> String {
    std::fs::read_to_string(fixture(&format!("{DIR}/{case}/{file}"))).unwrap()
}

/// Inputs without a Q dev constraint key (legacy `shake_*` keys, or none).
const RULE_CASES: [&str; 2] = ["gapsys_legacy_keys_l050", "gapsys_no_keys_l050"];

/// The case's input as rustFEP runs it: `constraint_rules dev` added to the
/// [`RULE_CASES`] (SC9).
fn input_text(case: &str) -> String {
    let t = text(case, "run.inp");
    if RULE_CASES.contains(&case) {
        t.replacen("[MD]\n", "[MD]\nconstraint_rules dev\n", 1)
    } else {
        t
    }
}

fn rule(case: &str) -> String {
    cases()["cases"][case]["rule"].as_str().unwrap().to_string()
}

/// A fresh scratch directory `<prefix>_<case>` with the case's inputs.
fn scratch(prefix: &str, case: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("softcons_{prefix}_{case}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::copy(
        fixture(&format!("{DIR}/{}.top", rule(case))),
        dir.join("system.top"),
    )
    .unwrap();
    std::fs::copy(
        fixture(&format!("{DIR}/{case}/system.fep")),
        dir.join("system.fep"),
    )
    .unwrap();
    let restart = rustfep::reference::repository_root()
        .join("reference/system")
        .join(format!("{DIR}/{case}/restart.re"));
    if restart.is_file() {
        std::fs::copy(restart, dir.join("restart.re")).unwrap();
    }
    dir
}

/// Q's files that rustFEP still writes (the energies go to the table).
const FILES: [&str; 2] = ["run.dcd", "final.re"];

/// The run's trajectory and restart (`names`) are Q's bytes; its energy
/// table holds Q's `run.en` and `run.en.fhe` (docs/foreign-work-table.md).
fn compare(case: &str, dir: &Path, frames: &[rustfep::energy_table::Frame], names: [&str; 2]) {
    for (ours, f) in names.iter().zip(FILES) {
        let got = std::fs::read(dir.join(ours)).unwrap_or_else(|e| panic!("{case}/{ours}: {e}"));
        let want = std::fs::read(fixture(&format!("{DIR}/{case}/{f}"))).unwrap();
        assert!(
            got == want,
            "{case}/{f} differs ({} vs {} bytes, first byte {:?})",
            got.len(),
            want.len(),
            got.iter().zip(&want).position(|(a, b)| a != b)
        );
    }
    foreign_table::check(
        case,
        frames,
        &std::fs::read(fixture(&format!("{DIR}/{case}/run.en"))).unwrap(),
        &text(case, "run.en.fhe"),
    );
    foreign_table::assert_no_energy_files(case, dir);
}

/// SC4: rustFEP's run of the case's own input writes Q's trajectory and
/// restart, and its energy table holds Q's energy and foreign-work files.
fn oracle_run_input(case: &str) -> String {
    let t = text(case, "run.inp");
    if matches!(case, "rst_adaptive" | "rst_zero") {
        t.replacen("[MD]\n", "[MD]\nlincs_reproject_restart on\n", 1)
    } else {
        t
    }
}

fn run(case: &str) {
    let dir = scratch("run", case);
    let summary = qdyn::run_with(
        &oracle_run_input(case),
        &dir,
        &mut std::io::sink(),
        collect(),
    )
    .unwrap_or_else(|e| panic!("{case}: {e}"));
    compare(case, &dir, &summary.energy_table, FILES);
    println!(
        "{case}: run.dcd, final.re identical; table = run.en, run.en.fhe (threads {})",
        rustfep::par::threads()
    );
}

fn window_cases() -> Vec<String> {
    let mut v = Vec::new();
    for m in METHODS {
        for s in SETS {
            for w in WINDOWS {
                v.push(format!("{m}_{s}_{w}"));
            }
        }
        v.push(format!("{m}_geometric_lincs_settle_l050"));
    }
    v.push("gapsys_lincs_settle_validate_l050".into());
    v.push("beutler_shake_direct_l050".into());
    v
}

// ---------------------------------------------------------------- SC2

fn onoff(v: bool) -> &'static str {
    if v { "on " } else { "off" }
}

fn algorithm(a: ConstraintAlgorithm) -> &'static str {
    match a {
        ConstraintAlgorithm::Shake => "SHAKE",
        ConstraintAlgorithm::Settle => "SETTLE",
        ConstraintAlgorithm::Lincs => "LINCS",
    }
}

#[test]
fn sc2_constraint_echo_matches_q() {
    let all = cases();
    let mut n = 0;
    for (case, data) in all["cases"].as_object().unwrap() {
        let dir = scratch("echo", case);
        let inp = input::parse(&input_text(case)).unwrap();
        let top = topology::read(&dir.join("system.top")).unwrap();
        let f = fep::load(&text(case, "system.fep"), &top).unwrap();
        let sys = System::try_new(&top, Some(&f), &inp).unwrap();
        let line = |part: &str, v: bool| {
            format!("{:<31}= {}", format!("Constrain {part}"), onoff(v))
                .trim_end()
                .to_string()
        };
        let got = vec![
            line("solvent", inp.shake_solvent),
            line("solute", inp.shake_solute),
            line("bonds to hydrogen", inp.shake_hydrogens),
            format!(
                "Constraint algorithms = {} {}",
                algorithm(inp.solute_constraint),
                algorithm(inp.solvent_constraint)
            ),
            Constraints::report(&sys.constraints, &sys.shake),
        ];
        let want: Vec<String> = data["echo"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        assert_eq!(got, want, "{case}");
        n += 1;
    }
    assert_eq!(n, all["cases"].as_object().unwrap().len());
    println!("SC2: {n} cases echo Q's constraint setup");
}

// ---------------------------------------------------------------- SC3

fn same(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a == 0.0 && b == 0.0)
}

fn check_vec(tag: &str, ours: &[f64], q: &[f64]) {
    assert_eq!(ours.len(), q.len(), "{tag}: length");
    let bad: Vec<usize> = (0..q.len()).filter(|&k| !same(ours[k], q[k])).collect();
    if let Some(&k) = bad.first() {
        panic!(
            "{tag}: {} of {} components differ; first [{}:{}] ours {:e} Q {:e}",
            bad.len(),
            q.len(),
            k / 3,
            k % 3,
            ours[k],
            q[k]
        );
    }
}

fn check_value(tag: &str, ours: f64, q: &Value) {
    let q = q.as_f64().unwrap();
    assert!(same(ours, q), "{tag}: ours {ours:e} Q {q:e}");
}

struct Dumped {
    top: topology::Topology,
    fep: fep::Fep,
    inp: input::QdynInput,
    frames: Vec<Value>,
    /// Per frame: x, v, d.
    data: Vec<f64>,
}

fn dumped(case: &str) -> Dumped {
    let meta = cases()["cases"][case].clone();
    let top = topology::read(&fixture(&format!("{DIR}/{}.top", rule(case)))).unwrap();
    let fep = fep::load(&text(case, "system.fep"), &top).unwrap();
    let inp = input::parse(&text(case, "run.inp")).unwrap();
    let data = std::fs::read(fixture(&format!("{DIR}/{case}/dump.f64")))
        .unwrap()
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect();
    Dumped {
        top,
        fep,
        inp,
        frames: meta["frames"].as_array().unwrap().clone(),
        data,
    }
}

fn dumped_cases() -> Vec<String> {
    let mut v = Vec::new();
    for m in METHODS {
        for s in SETS {
            for w in ["l000", "l050", "l100"] {
                v.push(format!("{m}_{s}_{w}"));
            }
        }
        v.push(format!("{m}_geometric_lincs_settle_l050"));
    }
    v
}

fn static_terms(case: &str) -> usize {
    let c = dumped(case);
    let n = 3 * c.top.nat_pro;
    assert_eq!(c.data.len(), 3 * n * c.frames.len(), "{case}: dump size");
    let mut sys = System::try_new(&c.top, Some(&c.fep), &c.inp).unwrap();
    for (k, frame) in c.frames.iter().enumerate() {
        let b = &c.data[3 * n * k..3 * n * (k + 1)];
        let (x, v, dq) = (&b[..n], &b[n..2 * n], &b[2 * n..]);
        let step = frame["step"].as_u64().unwrap() as usize;
        let tag = format!("{case} step {step}");
        // The radial restraint uses the current free temperature.
        sys.temperature(&mut v.to_vec());
        sys.make_pair_lists(x);
        let sizes = sys.list_sizes();
        let counts = &frame["pair_counts"];
        assert_eq!(
            sizes[4] as u64,
            counts["nbqp"].as_u64().unwrap(),
            "{tag} nbqp"
        );
        assert_eq!(
            sizes[5] as u64,
            counts["nbqw"].as_u64().unwrap(),
            "{tag} nbqw"
        );
        let (e, d) = sys.pot_energy(step, x);
        let eq = rustfep::energy_file::q_state_energies(&e, &sys.lambdas);
        for (s, want) in frame["eq"].as_array().unwrap().iter().enumerate() {
            let got = &eq[s];
            for (key, val) in [
                ("total", got.total),
                ("qq_el", got.qq.0),
                ("qq_vdw", got.qq.1),
                ("qp_el", got.qp.0),
                ("qp_vdw", got.qp.1),
                ("qw_el", got.qw.0),
                ("qw_vdw", got.qw.1),
            ] {
                check_value(&format!("{tag} state {} {key}", s + 1), val, &want[key]);
            }
        }
        for (key, val) in [
            ("pp_el", e.pp_el),
            ("pp_vdw", e.pp_vdw),
            ("pw_el", e.pw_el),
            ("pw_vdw", e.pw_vdw),
            ("ww_el", e.ww_el),
            ("ww_vdw", e.ww_vdw),
            ("lrf", e.lrf),
            ("r_solvent_radial", e.radial),
            ("r_water_pol", e.water_pol),
            ("potential", e.totals(&sys.lambdas).potential),
            ("bond", e.bond),
            ("angle", e.angle),
            ("torsion", e.torsion),
            ("improper", e.improper),
        ] {
            check_value(&format!("{tag} {key}"), val, &frame["energies"][key]);
        }
        check_vec(&format!("{tag} gradient"), &d, dq);
    }
    c.frames.len()
}

#[test]
fn sc3_static_terms_match_q() {
    let mut frames = 0;
    let list = dumped_cases();
    for case in &list {
        frames += static_terms(case);
    }
    println!(
        "SC3: {} cases, {frames} frames: EQ, E%potential, bonded energies, gradient identical",
        list.len()
    );
}

// ---------------------------------------------------------------- SC5

const H: f64 = 1.0e-5;

/// The energy terms a solute atom can change (water–water and water
/// internal terms left out; see the criterion).
fn solute_energy(sys: &mut System, x: &[f64]) -> f64 {
    let (e, _) = sys.pot_energy(1, x);
    let t = e.totals(&sys.lambdas);
    let born: f64 = sys.lambdas.iter().zip(&e.born).map(|(l, b)| l * b).sum();
    e.bond
        + e.angle
        + e.torsion
        + e.improper
        + e.pp_el
        + e.pp_vdw
        + e.pw_el
        + e.pw_vdw
        + t.q.iter().sum::<f64>()
        + t.qx.0
        + t.qx.1
        + e.fix
        + e.shell
        + t.protein
        + e.lrf
        + born
}

#[test]
fn sc5_forces_match_finite_differences() {
    let mut total = 0;
    for m in METHODS {
        for s in SETS {
            for (l2, near) in [
                (0.0, "l000"),
                (0.25, "l000"),
                (0.5, "l050"),
                (0.75, "l100"),
                (1.0, "l100"),
            ] {
                let case = format!("{m}_{s}_{near}");
                let c = dumped(&case);
                let n = 3 * c.top.nat_pro;
                let k = 1; // the step-25 frame
                let x = c.data[3 * n * k..3 * n * k + n].to_vec();
                let inp_text = text(&case, "run.inp");
                let (head, _) = inp_text.split_once("[lambdas]\n").unwrap();
                let (_, foreign) = inp_text.split_once("[foreign_lambdas]").unwrap();
                let inp_text = format!(
                    "{}[lambdas]\n{:.12} {:.12}\n[foreign_lambdas]{foreign}",
                    head.replace("lrf on\n", "lrf off\n"),
                    1.0 - l2,
                    l2
                );
                let inp = input::parse(&inp_text).unwrap();
                assert!(!inp.use_lrf);
                let mut sys = System::try_new(&c.top, Some(&c.fep), &inp).unwrap();
                sys.make_pair_lists(&x);
                let (_, g) = sys.pot_energy(1, &x);
                let mut xp = x.clone();
                for a in 0..c.top.nat_solute {
                    for comp in 0..3 {
                        let i = 3 * a + comp;
                        xp[i] = x[i] + H;
                        let ep = solute_energy(&mut sys, &xp);
                        xp[i] = x[i] - H;
                        let em = solute_energy(&mut sys, &xp);
                        xp[i] = x[i];
                        let fd = (ep - em) / (2.0 * H);
                        let tol = 1.0e-6 * g[i].abs().max(1.0);
                        assert!(
                            (fd - g[i]).abs() <= tol,
                            "{case} lambda2 {l2}: atom {a} component {comp}: analytic {:e} \
                             finite difference {fd:e}",
                            g[i]
                        );
                        total += 1;
                    }
                }
            }
        }
    }
    println!("SC5: {total} solute gradient components match central differences");
}

// ---------------------------------------------------------------- SC4

#[test]
fn sc4_one_window_per_constraint_set_matches_q() {
    for s in SETS {
        run(&format!("gapsys_{s}_l050"));
    }
}

#[test]
#[ignore = "long: cargo test --release --test softcore_constraints -- --ignored"]
fn sc4_all_cases_match_q() {
    let list = window_cases();
    for case in &list {
        run(case);
    }
    println!("SC4: {} cases identical", list.len());
}

// ---------------------------------------------------------------- SC6

fn theta(restart: &Path, natom: usize, shells: usize) -> Vec<f32> {
    let r = Restart::read(&std::fs::read(restart).unwrap(), natom, false).unwrap();
    r.theta_corr(shells).unwrap().expect("polarisation offsets")
}

#[test]
fn sc6_restarts_match_q() {
    // The seed's offsets are nonzero, so the zero-offset override matters.
    let top = topology::read(&fixture(&format!("{DIR}/arithmetic.top"))).unwrap();
    let t = theta(
        &fixture(&format!("{DIR}/rst_seed/final.re")),
        top.nat_pro,
        3,
    );
    assert!(t.iter().any(|&v| v != 0.0), "seed offsets {t:?}");
    run("rst_seed");
    run("rst_adaptive");
    run("rst_zero");
}

/// SC6 and SC10 (3): the restarts from a `Start::State` carrying the seed's
/// nonzero offsets (the Python engine's path).
#[test]
fn sc6_restarts_from_state_match_q() {
    for case in ["rst_adaptive", "rst_zero"] {
        let dir = scratch("state", case);
        let inp = input::parse(&oracle_run_input(case)).unwrap();
        let loaded = qdyn::load(&inp, &dir).unwrap();
        // The state as the adaptive input reads the restart file: its
        // offsets are those of the file whichever case runs from it.
        let adaptive = input::parse(&oracle_run_input("rst_adaptive")).unwrap();
        let (state, _) = qdyn::initial_state(
            &adaptive,
            &loaded,
            Start::RestartFile {
                path: dir.join("restart.re"),
                name: "restart.re".into(),
            },
        )
        .unwrap();
        let offsets = state.theta_corr.clone().unwrap();
        assert!(offsets.iter().any(|&v| v != 0.0), "{offsets:?}");
        let outputs = Outputs {
            energy: Some(dir.join("run.en")),
            trajectory: Some(dir.join("run.dcd")),
            restart: Some(dir.join("final.re")),
        };
        let mut frames = Vec::new();
        qdyn::run_loaded(
            &inp,
            &loaded,
            Start::State(state),
            &outputs,
            |f| frames.push(qdyn::table_frame(&inp, &f)),
            &mut std::io::sink(),
        )
        .unwrap();
        compare(case, &dir, &frames, FILES);
        println!("{case} from a State with offsets {offsets:?}: identical to Q");
    }
}

// ---------------------------------------------------------------- SC10

/// (1) Library outputs: with `Outputs::energy` set, a nonlinear run still
/// writes neither the energy file nor a sidecar (docs/foreign-work-table.md,
/// decision 2); the `on_frame` table records hold Q's energies and works,
/// and the other files are named from `Outputs`.
#[test]
fn sc10_library_outputs_of_a_nonlinear_run() {
    let case = "gapsys_lincs_settle_l050";
    let dir = scratch("outputs", case);
    let inp = input::parse(&text(case, "run.inp")).unwrap();
    assert_eq!(inp.ene_file.as_deref(), Some("run.en"));
    let loaded = qdyn::load(&inp, &dir).unwrap();
    let outputs = Outputs {
        energy: Some(dir.join("other.en")),
        trajectory: Some(dir.join("other.dcd")),
        restart: Some(dir.join("other.re")),
    };
    let mut frames = Vec::new();
    let mut log = Vec::new();
    qdyn::run_loaded(
        &inp,
        &loaded,
        Start::Topology,
        &outputs,
        |f| frames.push(qdyn::table_frame(&inp, &f)),
        &mut log,
    )
    .unwrap();
    compare(case, &dir, &frames, ["other.dcd", "other.re"]);
    let log = String::from_utf8(log).unwrap();
    assert!(
        log.contains("no energy file run.en is written"),
        "the log says where the energies went"
    );
}

// ---------------------------------------------------------------- SC9

#[test]
fn sc9_rule_selection_matches_the_branch() {
    for case in RULE_CASES {
        // As written (Q main rules in rustFEP): refused, naming the fix.
        let dir = scratch("rules", case);
        let e = qdyn::run(&text(case, "run.inp"), &dir, &mut std::io::sink())
            .expect_err("a nonlinear input with Q main constraint rules must be refused");
        assert!(e.contains("constraint_rules dev"), "{case}: {e}");
        // With `constraint_rules dev`: the branch's files.
        let dir = scratch("rules_dev", case);
        let summary =
            qdyn::run_with(&input_text(case), &dir, &mut std::io::sink(), collect()).unwrap();
        compare(case, &dir, &summary.energy_table, FILES);
        println!("{case}: refused as written; with constraint_rules dev identical to Q");
    }
}
