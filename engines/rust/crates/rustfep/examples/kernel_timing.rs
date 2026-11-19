//! Times the solute-solute kernel, serial and threaded, on relaxed thrombin.
//! `RUSTFEP_THREADS=4 cargo run --release --example kernel_timing`
use rustfep::reference::fixture;
use rustfep::{fep, par, restart, topology};
use std::time::Instant;

fn main() {
    let top = topology::read(&fixture("solvated/thrombin.top")).unwrap();
    let f = fep::load(
        &std::fs::read_to_string(fixture("solvated/thrombin_mid.fep")).unwrap(),
        &top,
    )
    .unwrap();
    let data = std::fs::read(fixture("solvated/thrombin_relaxed.re")).unwrap();
    let x = restart::Restart::read(&data, top.nat_pro, false).unwrap().x;
    let q: Vec<usize> = f.iqseq.iter().map(|&a| a as usize - 1).collect();
    let sp = rustfep::nonbonded::SolutePairs::new(&top, &q);
    let pairs = sp.list(&x, 10.0);
    println!("{} pairs, {} threads", pairs.len(), par::threads());
    let n = x.len();
    let reps: usize = std::env::var("REPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(20);
    let t = Instant::now();
    let mut d1 = vec![0.0; n];
    let mut e1 = (0.0, 0.0);
    for _ in 0..reps.min(20) {
        d1.fill(0.0);
        e1 = sp.energy_shifted(&pairs, None, &x, &mut d1);
    }
    println!(
        "serial   {:.2} ms",
        t.elapsed().as_secs_f64() * 1e3 / reps.min(20) as f64
    );
    let t = Instant::now();
    let sc = sp.rows(&pairs);
    println!("scatter build {:.2} ms", t.elapsed().as_secs_f64() * 1e3);
    let mut buf = par::Buffers::default();
    let mut d2 = vec![0.0; n];
    let mut e2 = (0.0, 0.0);
    let t = Instant::now();
    for _ in 0..reps {
        d2.fill(0.0);
        sp.forces_par(&pairs, &sc, &mut buf, &x, &mut d2);
        e2 = (
            rustfep::nonbonded::SolutePairs::pp_el(&buf.terms),
            sp.pp_vdw(&buf.terms),
        );
    }
    println!(
        "threaded {:.2} ms",
        t.elapsed().as_secs_f64() * 1e3 / reps as f64
    );
    let same = d1.iter().zip(&d2).all(|(a, b)| a.to_bits() == b.to_bits()) && e1 == e2;
    println!("bit-identical: {same}");
    let mut terms: Vec<[f64; 3]> = Vec::new();
    let mut dvb: Vec<f64> = Vec::new();
    let t = Instant::now();
    for _ in 0..reps {
        sc.compute(&mut terms, &mut dvb, |k| {
            let p = &pairs[k];
            let (i3, j3) = (3 * p.i(), 3 * p.j());
            let dx = [x[j3] - x[i3], x[j3 + 1] - x[i3 + 1], x[j3 + 2] - x[i3 + 2]];
            let r2 = 1.0 / (dx[0] * dx[0] + dx[1] * dx[1] + dx[2] * dx[2]);
            let r = r2.sqrt();
            (r2 * r, [r, r2, r * r2])
        });
    }
    println!(
        "compute only {:.2} ms",
        t.elapsed().as_secs_f64() * 1e3 / reps as f64
    );
}
