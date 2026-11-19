//! Times the serial solute-solute kernel on relaxed
//! thrombin (one thread): `cargo run --release --example kernel_fast`.
use rustfep::reference::fixture;
use rustfep::{fep, restart, topology};
use std::time::Instant;

fn best(reps: usize, mut f: impl FnMut()) -> f64 {
    (0..reps)
        .map(|_| {
            let t = Instant::now();
            f();
            t.elapsed().as_secs_f64() * 1e3
        })
        .fold(f64::INFINITY, f64::min)
}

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
    let n = x.len();
    // `COUNT=scalar|none REPS=n`: only that kernel, n times (for
    // instruction counts with `/usr/bin/time -l`; subtract the `none` run).
    if let Ok(which) = std::env::var("COUNT") {
        let reps: usize = std::env::var("REPS").unwrap().parse().unwrap();
        let mut d = vec![0.0; n];
        for _ in 0..reps {
            if which == "scalar" {
                sp.energy_shifted(&pairs, None, &x, &mut d);
            }
        }
        println!("{} pairs x {reps}", pairs.len());
        return;
    }
    let mut d = vec![0.0; n];
    let mut e = (0.0, 0.0);
    let ms = best(15, || {
        d.fill(0.0);
        e = sp.energy_shifted(&pairs, None, &x, &mut d);
    });
    let h = d.iter().fold(0u64, |h, v| h.rotate_left(5) ^ v.to_bits());
    println!(
        "{} pairs, {ms:.2} ms, energies {e:?}, gradient hash {h:016x}",
        pairs.len()
    );
}
