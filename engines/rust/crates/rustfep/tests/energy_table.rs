//! The appendable energy table (specifications/energy-table.md, criteria T1–T5) on
//! Q's vacuum FEP run (`qdyn/vacuum_seed`: 2,500 steps, energy every 5,
//! a log block every step).

use rustfep::energy_file::read_frames;
use rustfep::energy_table::{self, Frame, IfExists, Q_TERMS, SYSTEM_TERMS};
use rustfep::md::BOLTZ;
use rustfep::qdyn::{self, Options, TableOutput};
use rustfep::qgpu_log::c_fixed;
use rustfep::reference::fixture;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    std::fs::create_dir_all(&dir).unwrap();
    for f in ["energy.csv", "other.csv"] {
        let _ = std::fs::write(dir.join(f), "");
    }
    dir
}

/// Runs vacuum_seed in `dir`; returns the summary and the log.
fn run(dir: &Path, opts: Options) -> (qdyn::Summary, String) {
    run_case("vacuum_seed", dir, opts)
}

/// Runs Q's qdyn case `name` (vacuum_seed or thrombin_seed) in `dir`.
fn run_case(name: &str, dir: &Path, opts: Options) -> (qdyn::Summary, String) {
    let (top, fep) = if name.starts_with("thrombin") {
        ("solvated/thrombin.top", "solvated/thrombin_mid.fep")
    } else {
        (
            "benzene_arithmetic_synthetic.top",
            "fep/benzene_fep_arithmetic_synthetic.fep",
        )
    };
    std::fs::copy(fixture(top), dir.join("system.top")).unwrap();
    std::fs::copy(fixture(fep), dir.join("system.fep")).unwrap();
    let text = std::fs::read_to_string(fixture(&format!("qdyn/{name}/run.inp"))).unwrap();
    let mut log = Vec::new();
    let summary = qdyn::run_with(&text, dir, &mut log, opts).unwrap();
    (summary, String::from_utf8(log).unwrap())
}

fn on() -> Options {
    Options {
        energy_table: true,
        ..Options::default()
    }
}

/// T1: one row per `.en` frame; step, lambdas and per-state terms equal.
#[test]
fn frames_match_the_energy_file() {
    frames_match("vacuum_seed", 5, 1.0);
    frames_match("thrombin_seed", 10, 0.1);
}

fn frames_match(name: &str, every: usize, stepsize_fs: f64) {
    let dir = scratch(&format!("energy_table_t1_{name}"));
    let (summary, _) = run_case(name, &dir, on());
    let en = std::fs::read(dir.join("run.en")).unwrap();
    let frames = read_frames(&en, 2, 0).unwrap();
    let table = &summary.energy_table;
    assert_eq!(table.len(), frames.len());
    assert_eq!(table.len(), summary.energy_frames);
    for (k, (row, f)) in table.iter().zip(&frames).enumerate() {
        assert_eq!(row.step, every * (k + 1));
        assert!((row.time_ps - row.step as f64 * stepsize_fs / 1000.0).abs() < 1e-12);
        for (s, st) in f.states.iter().enumerate() {
            assert_eq!(row.lambdas[s].to_bits(), st.lambda.to_bits());
            let want = [
                st.total,
                st.q[0],
                st.q[1],
                st.q[2],
                st.q[3],
                st.qx.0,
                st.qx.1,
                st.restraint,
                st.qq.0,
                st.qq.1,
                st.qp.0,
                st.qp.1,
                st.qw.0,
                st.qw.1,
            ];
            for (i, (a, b)) in row.q[s].iter().zip(want).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "step {} {}_{}",
                    row.step,
                    Q_TERMS[i],
                    s + 1
                );
            }
        }
    }
}

/// Log blocks by step: the `Tscale … Temp … Tfree` line and the block text.
fn log_blocks(log: &str) -> HashMap<usize, (String, String)> {
    let mut out = HashMap::new();
    let mut temp_line = String::new();
    let mut lines = log.lines().peekable();
    while let Some(line) = lines.next() {
        if line.starts_with("Tscale = ") {
            temp_line = line.to_string();
        } else if let Some(step) = line.strip_prefix("== STEP ") {
            let mut block = String::new();
            while let Some(l) = lines.peek() {
                if l.starts_with("[q-energies]") {
                    break;
                }
                block.push_str(lines.next().unwrap());
                block.push('\n');
            }
            out.insert(step.parse().unwrap(), (temp_line.clone(), block));
        }
    }
    out
}

/// T2: the system columns reproduce the log's lines; the temperatures
/// agree with the log's (QGPU's Boltzmann constant) to its last digit.
#[test]
fn system_terms_match_the_log() {
    system_terms_match("vacuum_seed");
    system_terms_match("thrombin_seed");
}

fn system_terms_match(name: &str) {
    let dir = scratch(&format!("energy_table_t2_{name}"));
    let (summary, log) = run_case(name, &dir, on());
    assert!(!summary.energy_table.is_empty());
    let blocks = log_blocks(&log);
    let f = |x: f64| c_fixed(x, 6);
    let qgpu_boltz = 0.001986;
    for row in &summary.energy_table {
        let (temp_line, block) = &blocks[&row.step];
        let s = &row.system;
        let want_lines = [
            format!("p\t{}\t{}\t{}\t{}", f(s[0]), f(s[1]), f(s[2]), f(s[3])),
            format!("w\t{}\t{}\t{}\t{}", f(s[4]), f(s[5]), f(s[6]), f(s[7])),
            format!("qp\t{}\t{}\t{}\t{}", f(s[8]), f(s[9]), f(s[10]), f(s[11])),
            format!("pp\t{}\t{}", f(s[12]), f(s[13])),
            format!("pw\t{}\t{}", f(s[14]), f(s[15])),
            format!("ww\t{}\t{}", f(s[16]), f(s[17])),
            format!("qx\t{}\t{}", f(s[18]), f(s[19])),
            format!("LRF\t{}", f(s[20])),
            format!("Uradx\t{}", f(s[21])),
            format!("Upolx\t{}", f(s[22])),
            format!("Ushell\t{}", f(s[23])),
            format!("Ufix\t{}", f(s[24])),
            format!("Upres\t{}", f(s[25])),
            format!("Total\t{}", f(s[26])),
        ];
        for want in &want_lines {
            assert!(
                block.lines().any(|l| l == want),
                "step {}: {want:?} not in the log block",
                row.step
            );
        }
        let [utot, upot, ukin, temp, tfree, ..] = row.energy_and_temperature;
        assert_eq!(utot, upot + ukin);
        let value = |key: &str| -> f64 {
            let rest = &temp_line[temp_line.find(key).unwrap() + key.len()..];
            rest.split(',').next().unwrap().trim().parse().unwrap()
        };
        for (key, ours) in [("Temp = ", temp), ("Tfree = ", tfree)] {
            let shown = ours * f64::from(BOLTZ) / qgpu_boltz;
            assert!(
                (shown - value(key)).abs() <= 5.01e-7,
                "step {}: {key}{} vs log {}",
                row.step,
                shown,
                value(key)
            );
        }
    }
    assert_eq!(SYSTEM_TERMS.len(), 27);
}

/// T3 and T4: exact round trip; appending; header mismatch is an error
/// that leaves the file unchanged.
#[test]
fn append_round_trip_and_mismatch() {
    let dir = scratch("energy_table_t3");
    let (summary, _) = run(&dir, on());
    let frames = &summary.energy_table;
    let path = dir.join("energy.csv");
    std::fs::write(&path, "").unwrap();
    energy_table::append(&path, "first", frames, IfExists::Error).unwrap();
    energy_table::append(&path, "second,run", &frames[..3], IfExists::Error).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines[0], energy_table::header(2, 0).trim_end());
    assert_eq!(lines.len(), 1 + frames.len() + 3);
    assert_eq!(lines.iter().filter(|l| l.starts_with("run,")).count(), 1);
    assert!(lines[1 + frames.len()].starts_with("\"second,run\","));
    for (line, frame) in lines[1..].iter().zip(frames) {
        let vals: Vec<&str> = line.split(',').collect();
        assert_eq!(vals[0], "first");
        assert_eq!(vals[1], "1");
        assert_eq!(vals[2], frame.step.to_string());
        let mut want = vec![frame.time_ps];
        want.extend(&frame.lambdas);
        want.extend(frame.energy_and_temperature);
        want.extend(frame.system);
        for s in &frame.q {
            want.extend(s);
        }
        assert_eq!(vals.len(), 3 + want.len());
        for (v, w) in vals[3..].iter().zip(want) {
            assert_eq!(v.parse::<f64>().unwrap().to_bits(), w.to_bits(), "{v}");
        }
    }
    // Three states against a two-state file: refused, file unchanged.
    let mut three: Vec<Frame> = frames[..1].to_vec();
    three[0].lambdas.push(0.0);
    three[0].q.push([0.0; 14]);
    let before = std::fs::read(&path).unwrap();
    assert!(energy_table::append(&path, "x", &three, IfExists::Error).is_err());
    assert_eq!(std::fs::read(&path).unwrap(), before);
}

/// T5: collecting the table changes none of Q's outputs.
#[test]
fn outputs_unchanged_with_the_table() {
    let (a, b) = (scratch("energy_table_t5a"), scratch("energy_table_t5b"));
    let (_, log_a) = run(&a, Options::default());
    let (summary, log_b) = run(&b, on());
    assert!(!summary.energy_table.is_empty());
    // The log is identical except for the wall-clock line.
    let timeless = |log: &str| -> Vec<String> {
        log.lines()
            .filter(|l| !l.starts_with("MD loop: "))
            .map(String::from)
            .collect()
    };
    assert_eq!(
        log_a.lines().filter(|l| l.starts_with("MD loop: ")).count(),
        1
    );
    assert_eq!(timeless(&log_a), timeless(&log_b));
    for f in ["run.en", "run.dcd", "final.re"] {
        assert_eq!(
            std::fs::read(a.join(f)).unwrap(),
            std::fs::read(b.join(f)).unwrap(),
            "{f}"
        );
        assert_eq!(
            std::fs::read(a.join(f)).unwrap(),
            std::fs::read(fixture(&format!("qdyn/vacuum_seed/{f}"))).unwrap(),
            "{f} vs Q"
        );
    }
}

/// G2: rows are streamed. A finished run's rows equal `rows` of the
/// collected frames; a run that fails after its first energy frames keeps
/// them (the log writer fails mid-run).
#[test]
fn rows_are_written_as_the_run_goes() {
    let dir = scratch("energy_table_g2");
    let path = dir.join("energy.csv");
    let table = |if_exists| TableOutput {
        path: path.clone(),
        run: "md_a".into(),
        if_exists,
    };
    let opts = Options {
        energy_table: true,
        table: Some(table(IfExists::Error)),
    };
    let (summary, _) = run(&dir, opts);
    let want = energy_table::header(2, 0) + &energy_table::rows("md_a", 1, &summary.energy_table);
    assert_eq!(std::fs::read_to_string(&path).unwrap(), want);

    /// A log that accepts `budget` bytes, then fails.
    struct Failing(usize);
    impl std::io::Write for Failing {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            if self.0 < b.len() {
                return Err(std::io::Error::other("log full"));
            }
            self.0 -= b.len();
            Ok(b.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let text = std::fs::read_to_string(fixture("qdyn/vacuum_seed/run.inp")).unwrap();
    let full = {
        let mut log = Vec::new();
        qdyn::run_with(&text, &dir, &mut log, Options::default()).unwrap();
        log.len()
    };
    let opts = Options {
        energy_table: false,
        table: Some(table(IfExists::Replace)),
    };
    let e = qdyn::run_with(&text, &dir, &mut Failing(full / 2), opts).unwrap_err();
    assert!(e.contains("log"), "{e}");
    let rows = std::fs::read_to_string(&path).unwrap();
    let n = rows.lines().count() - 1;
    assert!(
        n > 0 && n < summary.energy_table.len(),
        "{n} rows of a run failing half-way"
    );
    // The rows written are the finished run's first rows (same trajectory).
    assert!(want.starts_with(&rows), "streamed rows differ");
}

/// G3: a label already in the table is refused before the run (file
/// unchanged); `continue` adds part 2; `replace` drops the label's rows
/// and keeps the others in order.
#[test]
fn run_labels_are_guarded() {
    let dir = scratch("energy_table_g3");
    let path = dir.join("energy.csv");
    let (summary, _) = run(&dir, on());
    let frames = &summary.energy_table[..4];
    energy_table::append(&path, "md_a", frames, IfExists::Error).unwrap();
    energy_table::append(&path, "md_b", &frames[..2], IfExists::Error).unwrap();
    let before = std::fs::read(&path).unwrap();
    let e = energy_table::append(&path, "md_a", frames, IfExists::Error).unwrap_err();
    assert!(
        e.contains("--continue-run") && e.contains("--replace-run"),
        "{e}"
    );
    assert_eq!(std::fs::read(&path).unwrap(), before);
    // Refused before the run starts: no run output appears.
    let text = std::fs::read_to_string(fixture("qdyn/vacuum_seed/run.inp")).unwrap();
    let _ = std::fs::write(dir.join("final.re"), "");
    let opts = Options {
        energy_table: false,
        table: Some(TableOutput {
            path: path.clone(),
            run: "md_a".into(),
            if_exists: IfExists::Error,
        }),
    };
    assert!(qdyn::run_with(&text, &dir, &mut std::io::sink(), opts).is_err());
    assert_eq!(std::fs::read(dir.join("final.re")).unwrap(), b"");
    assert_eq!(std::fs::read(&path).unwrap(), before);

    energy_table::append(&path, "md_a", &frames[..1], IfExists::Continue).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    let last = text.lines().last().unwrap();
    assert!(last.starts_with("md_a,2,"), "{last}");

    energy_table::append(&path, "md_a", &frames[..3], IfExists::Replace).unwrap();
    let want = energy_table::header(2, 0)
        + &energy_table::rows("md_b", 1, &frames[..2])
        + &energy_table::rows("md_a", 1, &frames[..3]);
    assert_eq!(std::fs::read_to_string(&path).unwrap(), want);
}

/// G3: the default label is the energy file's stem.
#[test]
fn default_label_is_the_energy_file_stem() {
    let text = std::fs::read_to_string(fixture("qdyn/vacuum_seed/run.inp")).unwrap();
    let mut inp = rustfep::input::parse(&text).unwrap();
    inp.ene_file = Some("md_0500_0500.en".into());
    assert_eq!(
        qdyn::default_run_label(&inp, Path::new("x/run.inp")),
        "md_0500_0500"
    );
    inp.ene_file = None;
    assert_eq!(
        qdyn::default_run_label(&inp, Path::new("x/eq_1.inp")),
        "eq_1"
    );
}
