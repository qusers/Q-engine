//! Compare two Q topologies of the same atoms (e.g. qprep's and
//! `rustfep prep`'s): per-atom charge and LJ parameters, and per-component
//! energies with rustFEP's Q kernels at the first topology's coordinates
//! (vacuum, no cut-off). `--harmonise` gives the second topology the first's
//! Coulomb constant and 1-4 electrostatic scale (conventions, not
//! parameters), so the remaining differences are force-field parameters.
//!
//! cargo run --release --example compare_topologies -- q.top ours.top [--harmonise] [--round-charges] [--own-coords] [--impropers] [--round-like-qprep] [--jitter AMP]

use rustfep::bonded::BondedTerms;
use rustfep::nonbonded::SolutePairs;
use rustfep::topology::{self, Topology};

fn energies(top: &Topology, x: &[f64]) -> [f64; 6] {
    let bt = BondedTerms::new(top, None, false);
    let mut d = vec![0.0; x.len()];
    let b = bt.bond(0..bt.bonds.len(), x, &mut d);
    let a = bt.angle(0..bt.angles.len(), x, &mut d);
    let t = bt.torsion(0..bt.torsions.len(), x, &mut d);
    let i = bt.improper(0..bt.impropers.len(), x, &mut d);
    let sp = SolutePairs::new(top, &[]);
    let pairs = sp.list(x, 1.0e4);
    let (el, vdw) = sp.energy(&pairs, None, x, &mut d);
    [b, a, t, i, el, vdw]
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let a = topology::read(std::path::Path::new(&args[0])).expect("first topology");
    let mut b = topology::read(std::path::Path::new(&args[1])).expect("second topology");
    let harmonise = args.iter().any(|x| x == "--harmonise");
    assert_eq!(a.nat_pro, b.nat_pro, "atom counts differ");
    let n = a.nat_pro;
    // Per-atom parameters.
    let (mut dq, mut worst_q, mut dlj) = (0usize, (0.0f32, 0usize), 0usize);
    for k in 0..n {
        let d = (a.crg[k] - b.crg[k]).abs();
        if d > 1e-4 {
            dq += 1;
        }
        if d > worst_q.0 {
            worst_q = (d, k);
        }
        let (ta, tb) = (
            &a.atom_types[a.iac[k] as usize - 1],
            &b.atom_types[b.iac[k] as usize - 1],
        );
        let rel = |x: f64, y: f64| (x - y).abs() > 1e-3 * x.abs().max(y.abs()).max(1e-6);
        if rel(ta.avdw[0], tb.avdw[0]) || rel(ta.bvdw[0], tb.bvdw[0]) || rel(ta.mass, tb.mass) {
            if dlj < 10 {
                println!(
                    "atom {:5}: R*/eps/mass {:.4}/{:.5}/{:.3} ({}) vs {:.4}/{:.5}/{:.3} ({})",
                    k + 1,
                    ta.avdw[0],
                    ta.bvdw[0],
                    ta.mass,
                    ta.name,
                    tb.avdw[0],
                    tb.bvdw[0],
                    tb.mass,
                    tb.name
                );
            }
            dlj += 1;
        }
    }
    let qa: f64 = a.crg.iter().map(|&q| f64::from(q)).sum();
    let qb: f64 = b.crg.iter().map(|&q| f64::from(q)).sum();
    println!(
        "atoms {n}; net charge {qa:.4} vs {qb:.4}; charges differing > 1e-4: {dq} (max {:.5} at atom {}); LJ/mass differing: {dlj}",
        worst_q.0,
        worst_q.1 + 1
    );
    println!(
        "terms: bonds {} vs {}, angles {} vs {}, torsions {} vs {}, impropers {} vs {}",
        a.bonds.len(),
        b.bonds.len(),
        a.angles.len(),
        b.angles.len(),
        a.torsions.len(),
        b.torsions.len(),
        a.impropers.len(),
        b.impropers.len()
    );
    println!(
        "conventions: Coulomb {} vs {}, el14 {} vs {}",
        a.coulomb_constant, b.coulomb_constant, a.el14_scale, b.el14_scale
    );
    if harmonise {
        b.coulomb_constant = a.coulomb_constant;
        b.el14_scale = a.el14_scale;
    }
    if args.iter().any(|x| x == "--round-like-qprep") {
        // topo.f90::topo_save formats: bonds f9.3/f10.4, angles f9.3,
        // torsions and impropers f9.3/f10.3, R* f7.4, epsilon f10.7,
        // el14 f8.5, charges f7.4.
        let r = |v: f64, d: i32| (v * 10f64.powi(d)).round() / 10f64.powi(d);
        let r4 = |v: f32, d: i32| r(f64::from(v), d) as f32;
        for t in &mut b.bond_types {
            t.fk = r(t.fk, 3);
            t.bnd0 = r(t.bnd0, 4);
        }
        for t in &mut b.angle_types {
            t.fk = r(t.fk, 3);
            t.ang0 = r(t.ang0, 3);
        }
        for t in &mut b.torsion_types {
            t.fk = r4(t.fk, 3);
            t.rmult = r4(t.rmult, 3);
            t.deltor = r4(t.deltor, 3);
        }
        for t in &mut b.improper_types {
            t.fk = r4(t.fk, 3);
            t.imp0 = r4(t.imp0, 3);
        }
        for t in &mut b.atom_types {
            for j in 0..3 {
                t.avdw[j] = r(t.avdw[j], 4);
                t.bvdw[j] = r(t.bvdw[j], 7);
            }
        }
        b.el14_scale = r(b.el14_scale, 5);
        for q in &mut b.crg {
            *q = r4(*q, 4);
        }
    }
    if args.iter().any(|x| x == "--round-charges") {
        // qprep writes charges with four decimals (f7.4).
        for q in &mut b.crg {
            *q = ((f64::from(*q) * 1e4).round() / 1e4) as f32;
        }
    }
    if args.iter().any(|x| x == "--impropers") {
        use std::collections::BTreeMap;
        let key = |d: &rustfep::topology::Dihedral| {
            let mut v = [d.i, d.j, d.k, d.l];
            v.sort();
            v
        };
        let ma: BTreeMap<_, _> = a.impropers.iter().map(|d| (key(d), *d)).collect();
        let mb: BTreeMap<_, _> = b.impropers.iter().map(|d| (key(d), *d)).collect();
        let mut shown = 0;
        for (k, da) in &ma {
            let line = match mb.get(k) {
                None => format!("only in first: {:?}", (da.i, da.j, da.k, da.l)),
                Some(db) if (da.i, da.j, da.k, da.l) != (db.i, db.j, db.k, db.l) => {
                    let (pa, pb) = (
                        a.improper_types[da.cod as usize - 1],
                        b.improper_types[db.cod as usize - 1],
                    );
                    format!(
                        "order {:?} {:?} vs {:?} {:?}",
                        (da.i, da.j, da.k, da.l),
                        pa,
                        (db.i, db.j, db.k, db.l),
                        pb
                    )
                }
                Some(db) => {
                    let (pa, pb) = (
                        a.improper_types[da.cod as usize - 1],
                        b.improper_types[db.cod as usize - 1],
                    );
                    if (pa.fk - pb.fk).abs() > 1e-3 {
                        format!("params {:?} {:?} vs {:?}", (da.i, da.j, da.k, da.l), pa, pb)
                    } else {
                        continue;
                    }
                }
            };
            if shown < 2000 {
                let r = |i: i32| {
                    a.residues
                        .iter()
                        .rev()
                        .find(|r| r.start <= i)
                        .map_or("?".to_string(), |r| r.name.clone())
                };
                println!("{line}  [{}]", r(da.i));
            }
            shown += 1;
        }
        for (k, db) in &mb {
            if !ma.contains_key(k) {
                if shown < 25 {
                    println!("only in second: {:?}", (db.i, db.j, db.k, db.l));
                }
                shown += 1;
            }
        }
        println!("{shown} improper differences");
    }
    let mut x = a.xtop.clone();
    // --jitter AMP: displace every coordinate deterministically by up to
    // ±AMP Å (both topologies see the same coordinates), to probe terms
    // that vanish near equilibrium (out-of-plane impropers).
    if let Some(k) = args.iter().position(|v| v == "--jitter") {
        let amp: f64 = args[k + 1].parse().expect("--jitter AMP");
        let mut s: u64 = 0x9E37_79B9_7F4A_7C15;
        for v in &mut x {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            *v += amp * ((s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0);
        }
    }
    let ea = energies(&a, &x);
    // --own-coords: each topology at its own coordinates (same topology,
    // different hydrogen positions).
    let xb = if args.iter().any(|x| x == "--own-coords") {
        b.xtop.clone()
    } else {
        x.clone()
    };
    let eb = energies(&b, &xb);
    let names = ["bond", "angle", "torsion", "improper", "coulomb", "vdw"];
    let (mut ta, mut tb) = (0.0, 0.0);
    for k in 0..6 {
        println!(
            "{:9} {:14.4} {:14.4}  diff {:10.4}",
            names[k],
            ea[k],
            eb[k],
            eb[k] - ea[k]
        );
        ta += ea[k];
        tb += eb[k];
    }
    println!("{:9} {ta:14.4} {tb:14.4}  diff {:10.4}", "total", tb - ta);
}
