//! Criterion C of docs/t13-kernel-check.md: fast against exact mode at
//! one campaign frame, policy A of `tests/fast_mode.rs` (same bounds).
//!
//! `cargo run --release --example t13_fast_static -- DIR RESTART`
//! (DIR holds `run.inp` and the files it names; RESTART is the frame).
//! With a third argument `singularity` it instead compares exact mode with
//! and without Q dev's bonded singularity handling (`1ba96fe8`, criterion
//! B): the largest gradient difference and the bonded energy differences.
//! With `qdump DUMP` it compares exact mode's first force call at Q's dumped
//! coordinates (`X` of the first `STEP` of a `BENDFEP_DUMP` dump) with Q's `D`.
use rustfep::input;
use rustfep::md::{Energies, System};
use rustfep::qdyn::{self, Start};
use std::path::{Path, PathBuf};

const EPS: f64 = f64::EPSILON;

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

fn system(dir: &Path, restart: &Path) -> (System, Vec<f64>) {
    let text = std::fs::read_to_string(dir.join("run.inp")).unwrap();
    let inp = input::parse(&text).unwrap();
    let loaded = qdyn::load(&inp, dir).unwrap();
    // `topology`: the topology coordinates (eq1's start).
    let start = if restart == Path::new("topology") {
        Start::Topology
    } else {
        Start::RestartFile {
            path: PathBuf::from(restart),
            name: restart.display().to_string(),
        }
    };
    let (state, _) = qdyn::initial_state(&inp, &loaded, start).unwrap();
    let x = state.x.clone();
    let mut sys = qdyn::system_at(&inp, &loaded, &state).unwrap();
    // The radial solvent restraint uses Tfree of the last temperature call
    // (md_run calls temperature before the first force call).
    let mut v = state.v.clone();
    sys.temperature(&mut v);
    (sys, x)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (dir, restart) = (Path::new(&args[0]), Path::new(&args[1]));
    if args.get(2).map(String::as_str) == Some("singularity") {
        return singularity(dir, restart);
    }
    if args.get(2).map(String::as_str) == Some("qdump") {
        return qdump(dir, restart, Path::new(&args[3]));
    }
    let (mut exact, x) = system(dir, restart);
    let (mut fast, _) = system(dir, restart);
    exact.set_fast(false);
    fast.set_fast(true);
    exact.make_pair_lists(&x);
    fast.make_pair_lists(&x);
    let (ee, de) = exact.pot_energy(0, &x);
    let (ef, df) = fast.pot_energy(0, &x);
    let (abs, count) = fast.fast_diagnostics();
    let (mut worst, mut differing, mut fails, mut max_abs) = (0.0f64, 0usize, 0usize, 0.0f64);
    for k in 0..x.len() {
        let n = count[k / 3] + 64;
        let bound = (2 * n + 16) as f64 * EPS * abs[k];
        let diff = (df[k] - de[k]).abs();
        differing += usize::from(diff != 0.0);
        max_abs = max_abs.max(diff);
        if abs[k] > 0.0 {
            worst = worst.max(diff / bound);
        }
        fails += usize::from(diff > bound);
    }
    let nq = exact.q.as_ref().map_or(0, |(qp, _)| qp.iqseq.len());
    let sizes = exact.list_sizes();
    let mut worst_e = 0.0f64;
    let mut efails = Vec::new();
    let mut rows = components(&ee, sizes, nq);
    let other = components(&ef, sizes, nq);
    let n10 = 2 * 10 * x.len() / 3 + 16;
    for (key, a, b) in [
        ("lrf", ee.lrf, ef.lrf),
        ("bond", ee.bond, ef.bond),
        ("angle", ee.angle, ef.angle),
        ("torsion", ee.torsion, ef.torsion),
        ("improper", ee.improper, ef.improper),
    ] {
        rows.push((key.to_string(), a, n10));
        let _ = b;
    }
    let mut others: Vec<f64> = other.iter().map(|r| r.1).collect();
    others.extend([ef.lrf, ef.bond, ef.angle, ef.torsion, ef.improper]);
    for ((key, a, n), b) in rows.into_iter().zip(others) {
        let bound = (2 * n + 16) as f64 * EPS * a.abs();
        if (a - b).abs() > bound {
            efails.push(format!("{key}: {a} vs {b}"));
        }
        if bound > 0.0 {
            worst_e = worst_e.max((a - b).abs() / bound);
        }
    }
    println!(
        "{}: {differing} of {} gradient components differ, max |dd| {max_abs:.3e}, worst {worst:.3} of the bound, {fails} over; energies worst {worst_e:.3e} of the bound, over: {efails:?}",
        restart.display(),
        x.len()
    );
    if fails > 0 || !efails.is_empty() {
        std::process::exit(1);
    }
}

fn singularity(dir: &Path, restart: &Path) {
    let (mut main, x) = system(dir, restart);
    let (mut dev, _) = system(dir, restart);
    dev.bonded.qgpu_singularity = true;
    if let Some((_, qb)) = &mut dev.q {
        qb.qgpu_singularity = true;
    }
    for s in [&mut main, &mut dev] {
        s.set_fast(false);
        s.make_pair_lists(&x);
    }
    let (em, dm) = main.pot_energy(0, &x);
    let (ed, dd) = dev.pot_energy(0, &x);
    let (mut max_abs, mut max_rel, mut differing, mut at) = (0.0f64, 0.0f64, 0usize, 0usize);
    for k in 0..x.len() {
        let diff = (dm[k] - dd[k]).abs();
        differing += usize::from(diff != 0.0);
        if diff > max_abs {
            max_abs = diff;
            at = k;
        }
        if dm[k] != 0.0 {
            max_rel = max_rel.max(diff / dm[k].abs());
        }
    }
    let mut energies = vec![
        ("angle", em.angle, ed.angle),
        ("torsion", em.torsion, ed.torsion),
        ("improper", em.improper, ed.improper),
    ];
    for (s, (a, b)) in em.q_bonded.iter().zip(&ed.q_bonded).enumerate() {
        energies.push((["q_angle[0]", "q_angle[1]"][s.min(1)], a[1], b[1]));
        energies.push((["q_torsion[0]", "q_torsion[1]"][s.min(1)], a[2], b[2]));
        energies.push((["q_improper[0]", "q_improper[1]"][s.min(1)], a[3], b[3]));
    }
    let worst_e = energies
        .iter()
        .map(|(_, a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    println!(
        "{}: singularity on/off: {differing} of {} gradient components differ, max |dd| {max_abs:.3e} (component {at}, |d| {:.3e}), max rel {max_rel:.3e}; bonded energies max |dE| {worst_e:.3e}: {energies:?}",
        restart.display(),
        x.len(),
        dm[at].abs()
    );
}

/// The `X` and `D` arrays of the first `STEP` block of a `BENDFEP_DUMP` dump.
fn dump_arrays(path: &Path) -> (Vec<f64>, Vec<f64>) {
    let text = std::fs::read_to_string(path).unwrap();
    let (mut x, mut d) = (Vec::new(), Vec::new());
    let mut target: Option<&mut Vec<f64>> = None;
    let mut started = false;
    for line in text.lines() {
        let word = line.split_whitespace().next().unwrap_or("");
        match word {
            "STEP" if started => break,
            "STEP" => started = true,
            "X" if started => target = Some(&mut x),
            "D" if started => target = Some(&mut d),
            w if started && w.starts_with(|c: char| c.is_ascii_alphabetic()) => target = None,
            _ => {
                if let Some(t) = target.as_mut() {
                    t.extend(line.split_whitespace().map(|v| v.parse::<f64>().unwrap()));
                }
            }
        }
    }
    (x, d)
}

fn qdump(dir: &Path, restart: &Path, dump: &Path) {
    let (mut sys, _) = system(dir, restart);
    // T13_SINGULARITY=1: with Q dev's 1ba96fe8 handling (compare with a dump
    // of unpatched Q dev).
    if std::env::var("T13_SINGULARITY").is_ok_and(|v| v == "1") {
        sys.bonded.qgpu_singularity = true;
        if let Some((_, qb)) = &mut sys.q {
            qb.qgpu_singularity = true;
        }
    }
    let (xq, dq) = dump_arrays(dump);
    sys.set_fast(false);
    sys.make_pair_lists(&xq);
    let (_, d) = sys.pot_energy(0, &xq);
    if let Ok(out) = std::env::var("T13_WRITE_D") {
        let text: Vec<String> = d.iter().map(|v| format!("{v:e}")).collect();
        std::fs::write(out, text.join("\n")).unwrap();
    }
    let (mut differing, mut max_abs) = (0usize, 0.0f64);
    for (a, b) in d.iter().zip(&dq) {
        differing += usize::from(a != b);
        max_abs = max_abs.max((a - b).abs());
    }
    println!(
        "{}: rustFEP exact vs Q D at the dumped X: {differing} of {} gradient components differ, max |dd| {max_abs:.3e}",
        dump.display(),
        dq.len()
    );
}
