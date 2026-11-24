//! Criterion V4 of docs/pr23-review.md: the fast-mode pair kernels of PR #23
//! (`FastPairs`, `FastPw`, `ww_energy_fast`, `qp_energy_fast`,
//! `qw_energy_fast`, the 2-lane LRF accumulation) against the exact mode
//! (bit-identical to Q `ebb00769`, or to the Q branches the fixtures
//! name) on inputs that `tests/fast_mode.rs` does not cover.
//!
//! Bounds as in `tests/fast_mode.rs`: policy A on the first force call per
//! gradient component and energy component; positions and velocities within
//! 1e-9 at every step of a 100-step trajectory, energies within
//! `1e-9·(1 + |E|)` at every fifth step. A periodic box runs the serial
//! kernels in both modes and must be bit-identical. Each case also states
//! which fast kernels its lists enter (`System::fast_kernels`), so that a
//! silent fallback cannot make it vacuous.
//!
//! Fixtures are read from `reference/system/` unchanged; a few cases change
//! the input or FEP text in memory (stated at the case).
//!
//! The small cases run in the default suite; the solvated ones with
//! `--ignored` (release).

use rustfep::md::{Energies, FastKernels, Minimize, System};
use rustfep::qdyn::{self, Loaded, Start};
use rustfep::reference::fixture;
use rustfep::{fep, input, topology};
use serde_json::Value;

const EPS: f64 = f64::EPSILON;
const STEPS: usize = 100;

struct Case {
    name: &'static str,
    top: String,
    fep: Option<String>,
    input: String,
    restart: Option<String>,
    /// Topology read with `iuse_switch_atom = 0` (in memory).
    no_switch: bool,
    /// The second water's hydrogens get +0.01 e and −0.01 e (in memory):
    /// a solvent that is not uniform, which the SPC fast kernels must not
    /// take (docs/pr23-review.md, V4, coordinator's review).
    odd_water: bool,
    /// What the fast kernels must evaluate themselves (`None`: the box).
    expect: Option<fn(&FastKernels) -> bool>,
    /// Text form of `expect`, for the failure message.
    what: &'static str,
}

fn read(rel: &str) -> String {
    std::fs::read_to_string(fixture(rel)).unwrap()
}

fn json(rel: &str) -> Value {
    serde_json::from_str(&read(rel)).unwrap()
}

/// `[MD]` steps set to the trajectory length (the minimisers keep theirs).
fn with_steps(input: &str) -> String {
    let mut out = String::new();
    for line in input.lines() {
        let key = line.split_whitespace().next().unwrap_or("");
        if key.eq_ignore_ascii_case("steps") {
            out.push_str(&format!("steps {STEPS}\n"));
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

/// The input without its FEP file and lambda sections.
fn without_fep(input: &str) -> String {
    let mut out = String::new();
    let mut skip = false;
    for line in input.lines() {
        let t = line.trim();
        if t.starts_with('[') {
            skip =
                t.eq_ignore_ascii_case("[lambdas]") || t.eq_ignore_ascii_case("[foreign_lambdas]");
        }
        if skip || t.starts_with("fep ") || t.starts_with("fep\t") {
            continue;
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}

/// The input without `[foreign_lambdas]` (Q main's linear soft-core
/// refuses them).
fn without_foreign(input: &str) -> String {
    let mut out = String::new();
    let mut skip = false;
    for line in input.lines() {
        if line.trim_start().starts_with('[') {
            skip = line.trim().eq_ignore_ascii_case("[foreign_lambdas]");
        }
        if !skip {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

fn softcons(
    case: &'static str,
    rule: &str,
    expect: fn(&FastKernels) -> bool,
    what: &'static str,
) -> Case {
    let dir = format!("softcore-constraints/{case}");
    Case {
        name: case,
        top: format!("softcore-constraints/{rule}.top"),
        fep: Some(read(&format!("{dir}/system.fep"))),
        input: with_steps(&read(&format!("{dir}/run.inp"))),
        restart: None,
        no_switch: false,
        odd_water: false,
        expect: Some(expect),
        what,
    }
}

fn softcore_json(case: &'static str, expect: fn(&FastKernels) -> bool, what: &'static str) -> Case {
    let meta = json(&format!("softcore/{case}.json"));
    Case {
        name: case,
        top: format!("softcore/{}", meta["topology"].as_str().unwrap()),
        fep: Some(meta["fep"].as_str().unwrap().to_string()),
        input: with_steps(meta["input"].as_str().unwrap()),
        restart: None,
        no_switch: false,
        odd_water: false,
        expect: Some(expect),
        what,
    }
}

fn minconstr(
    case: &'static str,
    fep_rel: &str,
    expect: fn(&FastKernels) -> bool,
    what: &'static str,
) -> Case {
    Case {
        name: case,
        top: "sphere/na_water_shake_constraints.top".into(),
        fep: Some(read(fep_rel)),
        // The case's own MD length after the minimiser.
        input: with_steps(&read(&format!("minconstr/{case}/run.inp"))),
        restart: None,
        no_switch: false,
        odd_water: false,
        expect: Some(expect),
        what,
    }
}

/// Fixture JSON with an `input` and a FEP file beside it.
fn json_case(
    name: &'static str,
    meta_rel: &str,
    top_rel: &str,
    fep_rel: Option<&str>,
    expect: fn(&FastKernels) -> bool,
    what: &'static str,
) -> Case {
    let meta = json(meta_rel);
    Case {
        name,
        top: top_rel.into(),
        fep: fep_rel.map(read),
        input: with_steps(meta["input"].as_str().unwrap()),
        restart: None,
        no_switch: false,
        odd_water: false,
        expect: Some(expect),
        what,
    }
}

// ------------------------------------------------------------ the cases

/// Geometric rule, Na⁺–benzene in SPC water, no FEP (the softcore-constraints
/// topology; its run input without the FEP file): real solute–solute and
/// solute–water pairs, switching atoms.
fn geometric_plain() -> Case {
    let mut c = softcons(
        "gapsys_geometric_lincs_settle_l050",
        "geometric",
        |k| {
            k.pp_pairs > 0
                && k.pw_pairs > 0
                && k.pw_spc_waters == 0
                && !k.ww_fast
                && k.qp_runs.is_none()
        },
        "pp > 0, generic pw > 0 (switching atoms), ww fallback (geometric)",
    );
    c.name = "geometric_plain_lincs_settle";
    c.fep = None;
    c.input = without_fep(&c.input);
    c
}

/// The same with the arithmetic rule: the 2-lane SPC water–water kernel.
fn arithmetic_plain() -> Case {
    let mut c = softcons(
        "gapsys_lincs_settle_l050",
        "arithmetic",
        |k| k.pp_pairs > 0 && k.pw_pairs > 0 && k.ww_fast && k.qp_runs.is_none(),
        "pp > 0, generic pw > 0, ww fast",
    );
    c.name = "arithmetic_plain_lincs_settle";
    c.fep = None;
    c.input = without_fep(&c.input);
    c
}

/// Linear (Q main) soft-core with non-zero `[softcore]` values on the
/// arithmetic Na⁺–benzene–water system: the benzene Q atoms of the
/// softcore-constraints FEP without its `softcore_method` line (in memory),
/// so `qp`/`qw` take the fast soft-core tables (benzene atoms within three
/// bonds of a Q atom are in the Q–Q list: no 1-4 Q–solute runs here; the
/// one 4-atom run of Na⁺ is split by the fast-mode blocks, so it goes
/// through the partial-run fallback).
fn linear_softcore_benzene() -> Case {
    let mut c = softcons(
        "gapsys_lincs_settle_l050",
        "arithmetic",
        |k| matches!(k.qp_runs, Some((f, _)) if f > 0) && k.qw_fast && k.ww_fast,
        "qp fast runs > 0, qw fast, ww fast",
    );
    c.name = "linear_softcore_benzene_lincs_settle";
    let fep = c.fep.take().unwrap();
    c.fep = Some(
        fep.lines()
            .filter(|l| {
                !l.starts_with("softcore_method") && !l.starts_with("softcore_use_max_potential")
            })
            .map(|l| format!("{l}\n"))
            .collect(),
    );
    // Linear soft-core keeps the constraint rules of the case.
    c.input = without_foreign(&c.input);
    c
}

/// Linear soft-core (`[softcore] 1 0.0 20.0`) on Na⁺ in the arithmetic
/// water system (`fep/na_softcore_arithmetic_synthetic.fep`, written for
/// the vacuum Na⁺–benzene topology; atom 13 is Na⁺ in both).
fn linear_softcore_na() -> Case {
    let mut c = softcons(
        "gapsys_lincs_settle_l050",
        "arithmetic",
        |k| matches!(k.qp_runs, Some((f, _)) if f > 0) && k.qw_fast && k.ww_fast,
        "qp fast runs > 0, qw fast (soft-core O), ww fast",
    );
    c.name = "linear_softcore_na_lincs_settle";
    c.fep = Some(read("fep/na_softcore_arithmetic_synthetic.fep"));
    c.input = without_foreign(&c.input);
    c
}

/// Three FEP states (in memory, from the case above): per-state tables.
fn three_states() -> Case {
    let mut c = linear_softcore_na();
    c.name = "three_states_linear_softcore_na";
    let fep = c.fep.take().unwrap();
    let fep = fep
        .replace("states 2", "states 3")
        .replace("1 1.0 0.0", "1 1.0 0.5 0.0")
        .replace("1 SOD SODX", "1 SOD SODX SODX")
        .replace("1 0.0 20.0", "1 0.0 10.0 20.0");
    assert!(fep.contains("states 3") && fep.contains("0.5 0.0") && fep.contains("10.0 20.0"));
    c.fep = Some(fep);
    c.input = c
        .input
        .replace("0.500000000000 0.500000000000", "0.5 0.3 0.2");
    assert!(c.input.contains("0.5 0.3 0.2"));
    c
}

/// Without switching atoms (topology flag cleared in memory; Q's
/// `nbpplis2`/`nbpwlis2` lists), geometric rule.
fn geometric_no_switch() -> Case {
    let mut c = geometric_plain();
    c.name = "geometric_plain_no_switch";
    c.no_switch = true;
    // The geometric topology's water hydrogens carry LJ (sqrt(B_H) = 0.03):
    // the generic pw kernel, not FastPw, without switching atoms too.
    c.expect = Some(|k| k.pp_pairs > 0 && k.pw_spc_waters == 0 && k.pw_pairs > 0 && !k.ww_fast);
    c.what = "pp > 0, generic pw (water H with LJ), ww fallback";
    c
}

fn linear_softcore_na_no_switch() -> Case {
    let mut c = linear_softcore_na();
    c.name = "linear_softcore_na_no_switch";
    c.no_switch = true;
    c.expect = Some(|k| {
        k.pw_spc_waters > 0
            && k.pw_pairs == 0
            && k.ww_fast
            && k.qw_fast
            && matches!(k.qp_runs, Some((f, _)) if f > 0)
    });
    c.what = "FastPw > 0, ww fast, qw fast, qp fast runs > 0";
    c
}

/// A solvent whose waters are not all alike (in memory, from the case
/// above): exact mode uses every atom's own charge, so the SPC fast
/// kernels, which take the first water's, must hand over to the per-atom
/// kernels.
fn nonuniform_water() -> Case {
    let mut c = linear_softcore_na_no_switch();
    c.name = "nonuniform_water";
    c.odd_water = true;
    // Without the `Solvent::uniform` guard this case entered FastPw and the
    // SPC water–water kernel and its gradient was off by 4.4e-2 kcal/mol/Å
    // (bound 2.7e-12). Q–water keeps the first water's charges in both
    // modes, as Q's `nonbon2_qw` does.
    c.expect = Some(|k| k.pw_spc_waters == 0 && k.pw_pairs > 0 && !k.ww_fast && k.qw_fast);
    c.what = "generic pw and ww fallback (per-atom charges), qw fast";
    c
}

fn cases_small() -> Vec<Case> {
    vec![
        // Geometric rule, real solute–solute pairs, no water, no FEP.
        json_case(
            "na_benzene_geometric",
            "na_benzene_geometric.json",
            "na_benzene_geometric.top",
            None,
            |k| k.pp_pairs > 0 && k.qp_runs.is_none(),
            "pp > 0",
        ),
        // Arithmetic, linear soft-core with zero offsets on Na⁺, solute pairs.
        json_case(
            "na_softcore_arithmetic_synthetic_mid",
            "fep/na_softcore_arithmetic_synthetic_mid.json",
            "na_benzene_arithmetic_synthetic.top",
            Some("fep/na_softcore_arithmetic_synthetic.fep"),
            |k| k.pp_pairs > 0 && matches!(k.qp_runs, Some((f, _)) if f > 0),
            "pp > 0, qp fast runs > 0",
        ),
        // Q atoms with library charges (arithmetic). Every benzene atom is
        // a Q atom: no Q–solute list, the Q–Q terms only (not a PR #23
        // kernel); kept for the library-charge input.
        json_case(
            "benzene_libcharges_arithmetic_mid",
            "qpairs/benzene_libcharges_arithmetic_mid.json",
            "benzene_arithmetic_synthetic.top",
            Some("qpairs/benzene_libcharges_arithmetic.fep"),
            |k| k.qp_runs == Some((0, 0)),
            "qp kernel entered with an empty list (all atoms are Q atoms)",
        ),
        json_case(
            "benzene_fep_arithmetic_synthetic_mid",
            "fep/benzene_fep_arithmetic_synthetic_mid.json",
            "benzene_arithmetic_synthetic.top",
            Some("fep/benzene_fep_arithmetic_synthetic.fep"),
            |k| k.qp_runs == Some((0, 0)),
            "qp kernel entered with an empty list (all atoms are Q atoms)",
        ),
        // Geometric linear soft-core (Q-atom LJ): qp falls back entirely.
        json_case(
            "benzene_softcore_geometric_synthetic_mid",
            "fep/benzene_softcore_geometric_synthetic_mid.json",
            "benzene_geometric.top",
            Some("fep/benzene_softcore_geometric_synthetic.fep"),
            |k| k.qp_runs.is_none(),
            "qp fallback (geometric)",
        ),
        // EVB (off-diagonals), geometric.
        json_case(
            "benzene_evb_mid",
            "evb/benzene_evb_mid.json",
            "benzene_geometric.top",
            Some("evb/benzene_evb.fep"),
            |k| k.qp_runs.is_none(),
            "qp fallback (geometric)",
        ),
    ]
}

fn cases_solvated() -> Vec<Case> {
    vec![
        geometric_plain(),
        arithmetic_plain(),
        geometric_no_switch(),
        linear_softcore_na_no_switch(),
        nonuniform_water(),
        linear_softcore_benzene(),
        linear_softcore_na(),
        three_states(),
        // Nonlinear soft-core with LINCS + SETTLE (Q dev rules), both rules.
        softcons(
            "gapsys_lincs_settle_l050",
            "arithmetic",
            |k| {
                k.pp_pairs > 0
                    && k.pw_pairs > 0
                    && k.ww_fast
                    && matches!(k.qp_runs, Some((f, _)) if f > 0)
                    && k.qw_fast
            },
            "pp, pw, ww, nonlinear qp and qw fast",
        ),
        softcons(
            "beutler_lincs_settle_l050",
            "arithmetic",
            |k| {
                k.pp_pairs > 0
                    && k.ww_fast
                    && matches!(k.qp_runs, Some((f, _)) if f > 0)
                    && k.qw_fast
            },
            "pp, ww, nonlinear qp and qw fast",
        ),
        softcons(
            "gapsys_geometric_lincs_settle_l050",
            "geometric",
            |k| {
                k.pp_pairs > 0
                    && k.pw_pairs > 0
                    && !k.ww_fast
                    && matches!(k.qp_runs, Some((f, _)) if f > 0)
                    && k.qw_fast
            },
            "pp, pw, nonlinear qp and qw fast; ww fallback (geometric)",
        ),
        softcons(
            "beutler_geometric_lincs_settle_l050",
            "geometric",
            |k| {
                k.pp_pairs > 0
                    && k.pw_pairs > 0
                    && !k.ww_fast
                    && matches!(k.qp_runs, Some((f, _)) if f > 0)
                    && k.qw_fast
            },
            "pp, pw, nonlinear qp and qw fast; ww fallback (geometric)",
        ),
        // Strict SHAKE under Q dev rules.
        softcons(
            "gapsys_shake_l050",
            "arithmetic",
            |k| k.pp_pairs > 0 && k.ww_fast,
            "pp, ww fast",
        ),
        // Three-atom solvent (solvent_type 1, geometric) with soft-core.
        softcore_json(
            "beutler_3atom_l050",
            |k| k.pp_pairs > 0 && k.pw_pairs > 0 && k.pw_spc_waters == 0 && !k.ww_fast && k.qw_fast,
            "pp, generic pw, nonlinear qw fast; ww fallback (three-atom)",
        ),
        softcore_json(
            "gapsys_3atom_l050",
            |k| k.pp_pairs > 0 && k.pw_pairs > 0 && k.pw_spc_waters == 0 && !k.ww_fast && k.qw_fast,
            "pp, generic pw, nonlinear qw fast; ww fallback (three-atom)",
        ),
        // Three-atom solvent, linear FEP on Na⁺ (no solute–solute pairs).
        json_case(
            "na_water_3atom",
            "solvent/na_water_3atom.json",
            "solvent/na_water_3atom.top",
            Some("solvent/na_water.fep"),
            |k| k.pw_pairs > 0 && !k.ww_fast && !k.qw_fast,
            "generic pw; ww/qw fallback (three-atom, geometric)",
        ),
        // No switching atoms, geometric, but the water hydrogens carry LJ
        // (sqrt(B_H) = 0.03): FastPw must not be taken, the generic pw
        // kernel and the serial ww/qw kernels run.
        json_case(
            "na_water_rcq_lis2",
            "qatom/na_water_rcq_lis2.json",
            "qatom/na_water_rcq_lis2.top",
            Some("qatom/na_water_rcq_lis2.fep"),
            |k| k.pw_spc_waters == 0 && k.pw_pairs > 0 && !k.ww_fast && !k.qw_fast,
            "generic pw, no FastPw (water H with LJ)",
        ),
        // FIRE (LINCS + SETTLE) then MD; steepest descent (SHAKE) then MD.
        minconstr(
            "na_fire_lincs_settle",
            "minconstr/na_c1c2.fep",
            |k| k.pw_pairs > 0,
            "pw entered",
        ),
        minconstr(
            "na_sd_shake",
            "sphere/na_water_minimize.fep",
            |k| k.pw_pairs > 0,
            "pw entered",
        ),
    ]
}

fn pbc_case() -> Case {
    json_case(
        "lig_box_arithmetic",
        "pbc/lig_box_arithmetic.json",
        "pbc/lig_box_arithmetic.top",
        Some("pbc/lig_box_arithmetic.fep"),
        |_| true,
        "",
    )
}

// ------------------------------------------------------------ the checks

/// The system of `case` in the given mode, after the start-up qdyn applies
/// before the dynamics (as `qdyn::run_loaded`): start state, initial
/// constraint projection, velocities from the seed.
fn build(case: &Case, fast: bool) -> (System, Vec<f64>, Vec<f64>, input::QdynInput) {
    let inp = input::parse(&case.input).unwrap_or_else(|e| panic!("{}: {e}", case.name));
    let mut top = topology::read(&fixture(&case.top)).unwrap();
    if case.no_switch {
        top.iuse_switch_atom = 0;
    }
    if case.odd_water {
        let ns = top.nat_solute;
        top.crg[ns + 4] += 0.01;
        top.crg[ns + 5] -= 0.01;
    }
    let fep = case
        .fep
        .as_ref()
        .map(|t| fep::load(t, &top).unwrap_or_else(|e| panic!("{}: {e}", case.name)));
    let loaded = Loaded { top, fep };
    let start = match &case.restart {
        Some(rel) => Start::RestartFile {
            path: fixture(rel),
            name: rel.clone(),
        },
        None => Start::Topology,
    };
    let (state, _) = qdyn::initial_state(&inp, &loaded, start).unwrap();
    let mut sys = qdyn::system_at(&inp, &loaded, &state).unwrap();
    sys.set_fast(fast);
    let (mut x, mut v) = (state.x, state.v);
    sys.project_initial(&mut x).unwrap();
    if inp.iseed > 0 {
        v = sys.startup(&mut x, inp.iseed, inp.tmaxw).unwrap().0;
    }
    (sys, x, v, inp)
}

/// The energy components the fast mode sums differently, with the number
/// of terms of each: `(name, value, terms)` (as `tests/fast_mode.rs`).
fn components(e: &Energies, sizes: [usize; 6], nq: usize) -> Vec<(String, f64, usize)> {
    let [pp, pw, _, ww, qp, qw] = sizes;
    let mut out = vec![
        ("pp_el".to_string(), e.pp_el, pp),
        ("pp_vdw".to_string(), e.pp_vdw, 2 * pp),
        ("pw_el".to_string(), e.pw_el, pw),
        ("pw_vdw".to_string(), e.pw_vdw, 2 * pw),
        ("ww_el".to_string(), e.ww_el, 9 * ww),
        ("ww_vdw".to_string(), e.ww_vdw, 18 * ww),
    ];
    for (s, q) in e.q.iter().enumerate() {
        out.push((format!("qp_el[{s}]"), q.qp_el, qp));
        out.push((format!("qp_vdw[{s}]"), q.qp_vdw, 2 * qp));
    }
    for (s, q) in e.qw.iter().enumerate() {
        out.push((format!("qw_el[{s}]"), q.0, 3 * qw * nq));
        out.push((format!("qw_vdw[{s}]"), q.1, 6 * qw * nq));
    }
    out
}

/// Policy A at the first force call (as `tests/fast_mode.rs`), and the
/// fast kernels the lists enter.
fn static_check(case: &Case) {
    let name = case.name;
    let (mut exact, x, _, _) = build(case, false);
    let (mut fast, _, _, _) = build(case, true);
    exact.make_pair_lists(&x);
    fast.make_pair_lists(&x);
    let kernels = fast
        .fast_kernels()
        .unwrap_or_else(|| panic!("{name}: fast mode not in effect"));
    let expect = case.expect.unwrap();
    assert!(
        expect(&kernels),
        "{name}: expected {}, got {kernels:?}",
        case.what
    );
    let (ee, de) = exact.pot_energy(0, &x);
    let (ef, df) = fast.pot_energy(0, &x);
    let (abs, count) = fast.fast_diagnostics();
    let (mut worst, mut differing) = (0.0f64, 0usize);
    for k in 0..x.len() {
        let n = count[k / 3] + 64;
        let bound = (2 * n + 16) as f64 * EPS * abs[k];
        let diff = (df[k] - de[k]).abs();
        differing += usize::from(diff != 0.0);
        if abs[k] > 0.0 {
            worst = worst.max(diff / bound);
        }
        assert!(diff <= bound, "{name}: gradient {k}: {diff:e} > {bound:e}");
    }
    let nq = exact.q.as_ref().map_or(0, |(qp, _)| qp.iqseq.len());
    let sizes = exact.list_sizes();
    let mut worst_e = 0.0f64;
    for ((key, a, n), (_, b, _)) in components(&ee, sizes, nq)
        .into_iter()
        .zip(components(&ef, sizes, nq))
    {
        let bound = (2 * n + 16) as f64 * EPS * a.abs();
        assert!((a - b).abs() <= bound, "{name}: {key}: {a} vs {b}");
        if bound > 0.0 {
            worst_e = worst_e.max((a - b).abs() / bound);
        }
    }
    for (key, a, b) in [
        ("lrf", ee.lrf, ef.lrf),
        ("bond", ee.bond, ef.bond),
        ("angle", ee.angle, ef.angle),
        ("torsion", ee.torsion, ef.torsion),
        ("improper", ee.improper, ef.improper),
        ("w_bond", ee.w_bond, ef.w_bond),
        ("w_angle", ee.w_angle, ef.w_angle),
    ] {
        let bound = (2 * 10 * x.len() / 3 + 16) as f64 * EPS * a.abs();
        assert!((a - b).abs() <= bound, "{name}: {key}: {a} vs {b}");
    }
    println!(
        "{name}: {kernels:?}; {differing} of {} gradient components differ, worst {worst:.3} \
         of the bound; energies worst {worst_e:.3e} of the bound",
        x.len()
    );
}

/// What `qdyn::run_loaded` does between the start-up and the first step:
/// `begin_md_run`, the temperature, the minimiser.
fn prepare(sys: &mut System, inp: &input::QdynInput, x: &mut [f64], v: &mut [f64]) {
    sys.make_pair_lists(x);
    sys.begin_md_run(v);
    sys.temperature(v);
    if inp.minimize && inp.min_method == Some(input::MinMethod::Fire) {
        let f = rustfep::md::Fire::from_input(inp);
        sys.fire_minimize(x, v, &f, &mut Vec::new()).unwrap();
    } else if inp.minimize {
        let m = Minimize {
            max_steps: inp.max_min_steps.unwrap_or(1000).max(0) as usize,
            tolerance: inp.min_tol.unwrap_or(f64::from(0.1f32)),
            step: inp.min_step.unwrap_or(f64::from(0.001f32)),
            q_dev: inp.constraint_rules == input::ConstraintRules::Dev,
        };
        sys.minimize(x, &m, |_, _, _| {}, &mut Vec::new());
        if inp.min_reset_wpol {
            sys.restraints.reset_polarisation_history();
        }
    }
}

/// Energies compared along the trajectory.
fn traced(sys: &System, e: &Energies) -> Vec<(String, f64)> {
    let nq = sys.q.as_ref().map_or(0, |(qp, _)| qp.iqseq.len());
    let mut out: Vec<(String, f64)> = components(e, [0; 6], nq)
        .into_iter()
        .map(|(k, v, _)| (k, v))
        .collect();
    let t = e.totals(&sys.lambdas);
    out.push(("potential".into(), t.potential));
    out.push(("lrf".into(), e.lrf));
    out.push(("restraint".into(), t.restraint));
    for (s, q) in e.q.iter().enumerate() {
        out.push((format!("qq_el[{s}]"), q.qq_el));
        out.push((format!("qq_vdw[{s}]"), q.qq_vdw));
    }
    out
}

/// `STEPS` steps (after the minimiser, if any) in both modes from the same
/// state: x/v within 1e-9, energies within `1e-9·(1 + |E|)` every fifth
/// step; with `identical`, everything bit for bit.
fn trajectory_check(case: &Case, identical: bool) {
    let name = case.name;
    let (mut exact, mut xe, mut ve, inp) = build(case, false);
    let (mut fast, mut xf, mut vf, _) = build(case, true);
    prepare(&mut exact, &inp, &mut xe, &mut ve);
    prepare(&mut fast, &inp, &mut xf, &mut vf);
    let worst_diff = |a: &[f64], b: &[f64]| {
        a.iter()
            .zip(b)
            .fold(0.0f64, |m, (p, q)| m.max((p - q).abs()))
    };
    let minimised = worst_diff(&xe, &xf).max(worst_diff(&ve, &vf));
    if identical {
        assert!(
            xe == xf && ve == vf,
            "{name}: after the start-up {minimised:e}"
        );
    } else {
        assert!(
            minimised <= 1e-9,
            "{name}: after the minimiser: x/v {minimised:e}"
        );
    }
    let (mut worst_x, mut worst_e) = (0.0f64, 0.0f64);
    let mut worst_key = String::new();
    for istep in 0..STEPS {
        let (ee, _) = exact.step(istep, &mut xe, &mut ve).unwrap();
        let (ef, _) = fast.step(istep, &mut xf, &mut vf).unwrap();
        worst_x = worst_x.max(worst_diff(&xe, &xf)).max(worst_diff(&ve, &vf));
        let (te, tf) = (traced(&exact, &ee), traced(&fast, &ef));
        if identical {
            assert!(
                xe == xf && ve == vf,
                "{name}: step {istep}: x/v {worst_x:e}"
            );
            for ((key, a), (_, b)) in te.iter().zip(&tf) {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{name}: step {istep} {key}: {a} vs {b}"
                );
            }
            continue;
        }
        if istep % 5 == 0 {
            for ((key, a), (_, b)) in te.iter().zip(&tf) {
                let rel = (a - b).abs() / (1.0 + a.abs());
                assert!(rel <= 1e-9, "{name}: step {istep} {key}: {a} vs {b}");
                if rel > worst_e {
                    worst_e = rel;
                    worst_key = format!("{key} at step {istep}, |E| {:.3e}", a.abs());
                }
            }
        }
        assert!(worst_x <= 1e-9, "{name}: step {istep}: x/v {worst_x:e}");
    }
    println!(
        "{name}: minimiser x/v {minimised:e}; {STEPS} steps, worst x/v {worst_x:e}, \
         worst energy rel {worst_e:e} ({worst_key}) (threads {})",
        rustfep::par::threads()
    );
}

#[test]
fn small_cases_fast_against_exact() {
    for case in cases_small() {
        static_check(&case);
        trajectory_check(&case, false);
    }
}

/// A periodic box runs the serial kernels in both modes: bit-identical.
#[test]
fn periodic_box_is_identical_in_both_modes() {
    let case = pbc_case();
    let (mut fast, x, _, _) = build(&case, true);
    fast.make_pair_lists(&x);
    assert!(
        !fast.fast() && fast.fast_kernels().is_none(),
        "box in fast mode"
    );
    trajectory_check(&case, true);
}

#[test]
#[ignore = "solvated systems: run with --release --ignored"]
fn solvated_cases_fast_against_exact() {
    let only = std::env::var("FAST_COVERAGE_CASE").ok();
    let mut failures = Vec::new();
    for case in cases_solvated() {
        if only.as_deref().is_some_and(|o| o != case.name) {
            continue;
        }
        let r = std::panic::catch_unwind(|| {
            static_check(&case);
            trajectory_check(&case, false);
        });
        if r.is_err() {
            failures.push(case.name);
        }
    }
    assert!(failures.is_empty(), "failed: {failures:?}");
}

/// Which fast kernels `tests/fast_mode.rs`'s thrombin case (the PR's own
/// test) enters, from one list build. Its Q–solute list has no 1-4 runs:
/// no fixture reaches that fallback of `qp_energy_fast` (reported).
#[test]
fn thrombin_lists_enter_the_fast_kernels() {
    let meta = json("solvated/thrombin_relaxed.json");
    let top = topology::read(&fixture("solvated/thrombin.top")).unwrap();
    let fep = fep::load(&read("solvated/thrombin_mid.fep"), &top).unwrap();
    let inp = input::parse(meta["input"].as_str().unwrap()).unwrap();
    let mut sys = System::new(&top, Some(&fep), &inp);
    sys.set_fast(true);
    let data = std::fs::read(fixture("solvated/thrombin_relaxed.re")).unwrap();
    let r = rustfep::restart::Restart::read(&data, top.nat_pro, false).unwrap();
    sys.make_pair_lists(&r.x);
    let k = sys.fast_kernels().unwrap();
    println!("thrombin: {k:?}");
    assert!(k.pp_pairs > 0 && k.pw_spc_waters > 0 && k.pw_pairs == 0 && k.ww_fast && k.qw_fast);
    assert!(matches!(k.qp_runs, Some((f, 0)) if f > 0), "{k:?}");
}

/// A production window outside the fixtures (docs/perf-softcore.md, G2):
/// `FAST_COVERAGE_DIR` holds `md.inp`, the topology and FEP file it names
/// and its restart file. Policy A at the first force call and the
/// 100-step trajectory bound; the fast Q–ordinary kernel must take runs.
/// Skipped when the variable is unset.
#[test]
#[ignore = "external input: FAST_COVERAGE_DIR, run with --release --ignored"]
fn external_window_fast_against_exact() {
    // Part of the fixture suite: without reference/system it fails like
    // the others (scripts/ci/fixture_free.py), not as a vacuous pass.
    fixture("manifest.json");
    let Ok(dir) = std::env::var("FAST_COVERAGE_DIR") else {
        println!("FAST_COVERAGE_DIR not set: skipped");
        return;
    };
    let dir = std::path::PathBuf::from(dir);
    let text = std::fs::read_to_string(dir.join("md.inp")).unwrap();
    let file = |key: &str| {
        let line = text
            .lines()
            .find(|l| l.split_whitespace().next() == Some(key))
            .unwrap_or_else(|| panic!("md.inp has no {key} line"));
        let name = line.split_whitespace().nth(1).unwrap();
        dir.join(name).to_string_lossy().into_owned()
    };
    let case = Case {
        name: "external_window",
        top: file("topology"),
        fep: Some(std::fs::read_to_string(file("fep")).unwrap()),
        input: with_steps(&text),
        restart: Some(file("restart")),
        no_switch: false,
        odd_water: false,
        expect: Some(|k| matches!(k.qp_runs, Some((f, _)) if f > 0) && k.qw_fast),
        what: "fast qp runs and fast qw",
    };
    static_check(&case);
    trajectory_check(&case, false);
}
