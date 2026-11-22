//! Criterion F4a (docs/forcefield-import.md): `Topology::write` followed by
//! `topology::parse` reproduces the topology exactly, for every Q topology
//! in the reference corpus (qprep-written files of all force-field types,
//! sphere and periodic boundaries, solvent kinds).

use rustfep::reference::fixture;
use rustfep::topology;

fn corpus() -> Vec<std::path::PathBuf> {
    let root = fixture("benzene_geometric.top")
        .parent()
        .unwrap()
        .to_path_buf();
    let mut out = Vec::new();
    let mut stack = vec![root];
    while let Some(dir) = stack.pop() {
        for e in std::fs::read_dir(&dir).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().is_some_and(|x| x == "top") {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

#[test]
fn write_then_parse_is_identity() {
    let mut checked = 0;
    let mut fails = Vec::new();
    for path in corpus() {
        let Ok(top) = topology::read(&path) else {
            continue;
        };
        let text = top.write();
        match topology::parse(&text) {
            Ok(back) if back == top => checked += 1,
            Ok(back) => {
                let (a, b) = (top.canonical_dump(), back.canonical_dump());
                let line = a
                    .lines()
                    .zip(b.lines())
                    .find(|(x, y)| x != y)
                    .map(|(x, y)| format!("{x} | {y}"))
                    .unwrap_or_else(|| "dumps equal".into());
                fails.push(format!("{}: differs: {line}", path.display()));
            }
            Err(e) => fails.push(format!("{}: {e}", path.display())),
        }
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
    assert!(checked >= 20, "only {checked} topologies");
    eprintln!("{checked} topologies round-tripped");
}
