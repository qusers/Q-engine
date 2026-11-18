//! gfortran F and I edit descriptors (`fortran::f_edit`, `fortran::i_edit`)
//! against `reference/system/qfep/format_cases.txt`
//! (scripts/reference/format_cases.py).

use rustfep::fortran::{f_edit, i_edit};
use rustfep::reference::fixture;

fn parse(spec: &str) -> (usize, usize) {
    let (w, d) = spec[1..].split_once('.').unwrap();
    (w.parse().unwrap(), d.parse().unwrap())
}

#[test]
fn edit_descriptors_match_gfortran() {
    let text = std::fs::read_to_string(fixture("qfep/format_cases.txt")).unwrap();
    let mut lines = text.lines();
    let header = lines.next().unwrap();
    let formats: Vec<(usize, usize)> = header
        .split("formats ")
        .nth(1)
        .unwrap()
        .split("; integers")
        .next()
        .unwrap()
        .split_whitespace()
        .map(parse)
        .collect();
    let iformats: Vec<usize> = header
        .split("integers ")
        .nth(1)
        .unwrap()
        .split_whitespace()
        .map(|s| s[1..].parse().unwrap())
        .collect();
    let (mut floats, mut ints) = (0, 0);
    for line in lines {
        let fields: Vec<&str> = line.split('|').collect();
        let key = fields[0].trim();
        if key.len() == 16 && !key.starts_with('-') && fields.len() == formats.len() + 2 {
            let x = f64::from_bits(u64::from_str_radix(key, 16).unwrap());
            for (k, &(w, d)) in formats.iter().enumerate() {
                assert_eq!(f_edit(w, d, x), fields[k + 1], "{x:e} f{w}.{d}");
            }
            floats += 1;
        } else {
            let v: i64 = key.parse().unwrap();
            for (k, &w) in iformats.iter().enumerate() {
                assert_eq!(i_edit(w, v), fields[k + 1], "{v} i{w}");
            }
            ints += 1;
        }
    }
    println!("{floats} values, {ints} integers");
    assert!(floats > 10_000 && ints > 20);
}
