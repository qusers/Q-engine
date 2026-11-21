//! Diagnostics for docs/fire-fix.md (I1, I2): runs the minimiser of a qdyn
//! input (FIRE or steepest descent), then reports the constrained-bond
//! lengths, the energy terms, the largest gradients and their nearest
//! contacts at the minimised structure, and runs MD steps until a failure.
//!
//!   cargo run --release --example fire_diag -- <dir> <input> [md_steps] [dump.f64]
//!
//! `FIRE_DIAG_NO_WPOL=1` leaves the water-polarisation restraint out of the
//! minimiser's potential (ablation I1b); the MD keeps it.
//! `FIRE_DIAG_ABLATE=d1` (or `d2`) runs the corrected FIRE without its
//! exact projection (or without its velocity projection). Not part of the
//! validated API: a research tool, exact mode only (`RUSTFEP_FAST=0`).

use rustfep::md::{Energies, Fire, Minimize, System};
use rustfep::restart::Restart;
use rustfep::{fep, input, topology};
use std::path::Path;

fn terms(e: &Energies, l: &[f64]) -> String {
    let t = e.totals(l);
    format!(
        "Epot {:.3} | bond {:.3} angle {:.3} tors {:.3} impr {:.3} | pp el {:.3} vdw {:.3} | pw el {:.3} vdw {:.3} | ww el {:.3} vdw {:.3} | q {:.3?} qx {:.3?} | fix {:.3} shell {:.3} rad {:.3} wpol {:.3} prot {:.3} lrf {:.3}",
        t.potential,
        e.bond,
        e.angle,
        e.torsion,
        e.improper,
        e.pp_el,
        e.pp_vdw,
        e.pw_el,
        e.pw_vdw,
        e.ww_el,
        e.ww_vdw,
        t.q,
        t.qx,
        e.fix,
        e.shell,
        e.radial,
        e.water_pol,
        t.protein,
        e.lrf
    )
}

fn dist(x: &[f64], i: usize, j: usize) -> f64 {
    ((x[3 * i] - x[3 * j]).powi(2)
        + (x[3 * i + 1] - x[3 * j + 1]).powi(2)
        + (x[3 * i + 2] - x[3 * j + 2]).powi(2))
    .sqrt()
}

fn report(sys: &mut System, x: &[f64], is_q: &[bool], label: &str) {
    println!("== {label}");
    // MD constraints.
    let mut dev: Vec<(f64, usize, usize, f64)> = Vec::new();
    for m in &sys.shake.molecules {
        for c in m {
            let r = dist(x, c.i, c.j);
            dev.push(((r - c.dist2.sqrt()).abs(), c.i, c.j, r));
        }
    }
    dev.sort_by(|a, b| b.0.total_cmp(&a.0));
    println!("constraints: {}; largest |r - r0|:", dev.len());
    for d in dev.iter().take(5) {
        println!(
            "  {:6}-{:<6} r {:.5} dev {:.3e} (solute {} {}, q {} {})",
            d.1 + 1,
            d.2 + 1,
            d.3,
            d.0,
            d.1 < sys.nat_solute,
            d.2 < sys.nat_solute,
            is_q[d.1],
            is_q[d.2]
        );
    }
    sys.make_pair_lists(x);
    let (e, g) = sys.pot_energy(0, x);
    println!("{}", terms(&e, &sys.lambdas));
    let mut gi: Vec<(f64, usize)> = (0..sys.natom)
        .map(|i| {
            (
                (g[3 * i].powi(2) + g[3 * i + 1].powi(2) + g[3 * i + 2].powi(2)).sqrt(),
                i,
            )
        })
        .collect();
    gi.sort_by(|a, b| b.0.total_cmp(&a.0));
    let grms = (g.iter().map(|a| a * a).sum::<f64>() / g.len() as f64).sqrt();
    println!("raw gradient RMS {grms:.4}; largest atoms:");
    for &(n, i) in gi.iter().take(8) {
        let mut near: Vec<(f64, usize)> = (0..sys.natom)
            .filter(|&j| j != i)
            .map(|j| (dist(x, i, j), j))
            .filter(|p| p.0 < 2.2)
            .collect();
        near.sort_by(|a, b| a.0.total_cmp(&b.0));
        let near: Vec<String> = near
            .iter()
            .take(4)
            .map(|(d, j)| format!("{}@{:.3}(m{:.0})", j + 1, d, sys.mass[*j]))
            .collect();
        println!(
            "  atom {:6} |g| {:12.3} mass {:6.3} q-atom {} solute {} near {}",
            i + 1,
            n,
            sys.mass[i],
            is_q[i],
            i < sys.nat_solute,
            near.join(" ")
        );
    }
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let dir = Path::new(&args[1]);
    let text = std::fs::read_to_string(dir.join(&args[2])).map_err(|e| e.to_string())?;
    let md_steps: usize = args.get(3).map_or(0, |s| s.parse().unwrap());
    let dump = args.get(4);
    let inp = input::parse(&text).map_err(|e| e.to_string())?;
    let top = topology::read(&dir.join(&inp.top_file)).map_err(|e| e.to_string())?;
    let fep = fep::load(
        &std::fs::read_to_string(dir.join(&inp.fep_file)).map_err(|e| e.to_string())?,
        &top,
    )
    .map_err(|e| e.to_string())?;
    let mut sys = System::try_new(&top, Some(&fep), &inp)?;
    let (mut x, mut v) = if inp.restart {
        let name = inp.restart_file.as_deref().unwrap();
        let r = Restart::read(
            &std::fs::read(dir.join(name)).map_err(|e| e.to_string())?,
            top.nat_pro,
            false,
        )
        .map_err(|e| e.0)?;
        (r.x, r.v)
    } else {
        (top.xtop.clone(), vec![0.0; 3 * top.nat_pro])
    };
    let mut is_q = vec![false; sys.natom];
    if let Some((qp, _)) = &sys.q {
        for &a in &qp.iqseq {
            is_q[a] = true;
        }
    }
    if inp.iseed > 0 {
        v = sys.startup(&mut x, inp.iseed, inp.tmaxw)?.0;
    }
    sys.begin_md_run(&mut v);
    sys.temperature(&mut v);
    report(&mut sys, &x, &is_q, "start");
    let no_wpol = std::env::var("FIRE_DIAG_NO_WPOL").is_ok_and(|s| s == "1");
    let mut lines = Vec::new();
    let x_before = x.clone();
    if inp.minimize {
        sys.skip_watpol = no_wpol;
        if inp.min_method == Some(input::MinMethod::Fire) {
            let mut f = Fire::from_input(&inp);
            // Single-variable ablations of the corrected FIRE.
            match std::env::var("FIRE_DIAG_ABLATE").as_deref() {
                Ok("d1") => f.exact_projection = false,
                Ok("d2") => f.project_velocities = false,
                _ => {}
            }
            println!(
                "FIRE corrected {} exact_projection {} project_velocities {}",
                f.corrected, f.exact_projection, f.project_velocities
            );
            let r = sys.fire_minimize(&mut x, &mut v, &f, &mut lines);
            for l in &lines {
                println!("{l}");
            }
            r?;
        } else {
            let m = Minimize {
                max_steps: inp.max_min_steps.unwrap_or(1000).max(0) as usize,
                tolerance: inp.min_tol.unwrap_or(f64::from(0.1f32)),
                step: inp.min_step.unwrap_or(f64::from(0.001f32)),
            };
            sys.minimize(&mut x, &m, |_, _, _| {}, &mut lines);
            for l in &lines {
                println!("{l}");
            }
            if inp.min_reset_wpol {
                sys.restraints.reset_polarisation_history();
            }
        }
        sys.skip_watpol = false;
    }
    let qmoved = (0..sys.natom)
        .filter(|&i| is_q[i])
        .map(|i| {
            let d = ((0..3)
                .map(|k| (x[3 * i + k] - x_before[3 * i + k]).powi(2))
                .sum::<f64>())
            .sqrt();
            (d, i)
        })
        .fold((0usize, 0.0f64, 0usize), |(n, m, at), (d, i)| {
            (
                n + usize::from(d != 0.0),
                if d > m { d } else { m },
                if d > m { i + 1 } else { at },
            )
        });
    println!(
        "Q-atoms moved by the minimiser: {} of {}, largest displacement {:.3e} A (atom {})",
        qmoved.0,
        is_q.iter().filter(|&&q| q).count(),
        qmoved.1,
        qmoved.2
    );
    if let Some(p) = dump {
        let bytes: Vec<u8> = x.iter().flat_map(|a| a.to_le_bytes()).collect();
        std::fs::write(p, bytes).map_err(|e| e.to_string())?;
    }
    report(&mut sys, &x, &is_q, "minimised");
    let mut tmax: f64 = 0.0;
    for istep in 0..md_steps {
        match sys.step(istep, &mut x, &mut v) {
            Ok((e, t)) => {
                tmax = tmax.max(t.temp);
                if istep % 500 == 0 || istep == 100 || istep == 95 {
                    println!(
                        "md step {istep}: T {:.3} Epot {:.3} wpol {:.3}",
                        t.temp,
                        e.totals(&sys.lambdas).potential,
                        e.water_pol
                    );
                }
            }
            Err(e) => {
                println!("md FAILED at step {istep}: {e}");
                report(&mut sys, &x, &is_q, "at failure");
                return Ok(());
            }
        }
    }
    println!("md completed {md_steps} steps, Tmax {tmax:.3}");
    Ok(())
}
