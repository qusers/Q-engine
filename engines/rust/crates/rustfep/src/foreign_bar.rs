//! BAR on the foreign-Hamiltonian works of the energy table
//! (specifications/foreign-work-table.md).
//!
//! A port of QligFEP's `analyze_fhe.py` (Q branch
//! `feature/softcore-charge-changing`, `998f7498a4`, which reads the Q
//! branch's `.fhe` sidecars) to the energy table: each run label plays the
//! role of one sidecar. It applies the same checks, the same count-corrected
//! BAR in log space (pymbar's `bar_zero` equation, solved by Brent's method
//! with SciPy's `brentq` defaults) and the same overlap diagnostics.

use std::collections::BTreeMap;

/// `KB_KCAL` of `analyze_fhe.py` (kcal/(mol K)).
pub const KB_KCAL: f64 = 0.001_987_204_258_640_83;
/// `LAMBDA_ATOL`.
pub const LAMBDA_ATOL: f64 = 1e-12;
/// Initial records discarded per run unless chosen otherwise (`DEFAULT_SKIP`).
pub const DEFAULT_SKIP: usize = 100;

/// The foreign works of one run (one window of one replicate).
#[derive(Debug, Clone, PartialEq)]
pub struct RunSamples {
    pub run: String,
    /// The soft-core method and parameters (`# method`,
    /// `# softcore_parameters` of the Q branch's sidecar).
    pub method: String,
    pub parameters: Vec<f64>,
    pub source_lambda1: f64,
    pub source_lambda2: f64,
    pub targets: Vec<f64>,
    /// `(part, step)` of each frame, in table order.
    pub steps: Vec<(u64, u64)>,
    /// Frame-major: `works[f][k]` = H(target k) − H(source) (kcal/mol).
    pub works: Vec<Vec<f64>>,
}

impl RunSamples {
    /// The work column to `target` (exactly one column within 1e-12).
    pub fn work_to(&self, target: f64) -> Result<Vec<f64>, String> {
        let hits: Vec<usize> = (0..self.targets.len())
            .filter(|&k| (self.targets[k] - target).abs() <= LAMBDA_ATOL)
            .collect();
        if hits.len() != 1 {
            return Err(format!(
                "{}: expected one target column for lambda2={target}, found {}",
                self.run,
                hits.len()
            ));
        }
        Ok(self.works.iter().map(|w| w[hits[0]]).collect())
    }
}

/// The runs with foreign works in an energy table (`name` for messages),
/// in the order of their first row, checked as `read_fhe` checks a sidecar.
pub fn read_table(text: &str, name: &str) -> Result<Vec<RunSamples>, String> {
    let records = crate::energy_table::records(text).map_err(|e| format!("{name}: {e}"))?;
    let Some((head, rows)) = records.split_first() else {
        return Err(format!("{name}: empty energy table"));
    };
    // RunSamples identifies windows by λ alone. Neither a source nor a
    // target scale may be discarded, even when the self work is zero.
    if head
        .iter()
        .any(|c| c == "rest_scale" || c.starts_with("foreign_rest_") || c.starts_with("rest_W_"))
    {
        return Err(format!(
            "{name}: BAR groups by lambda only; REST2 work requires matching both lambda and scale"
        ));
    }
    let col = |c: &str| head.iter().position(|h| h == c);
    let (Some(run), Some(part), Some(step), Some(l1), Some(l2)) = (
        col("run"),
        col("part"),
        col("step"),
        col("lambda_1"),
        col("lambda_2"),
    ) else {
        return Err(format!("{name}: not an energy table of a two-state run"));
    };
    if col("lambda_3").is_some() {
        return Err(format!("{name}: foreign work needs two FEP states"));
    }
    let lam: Vec<usize> = (1..)
        .map_while(|k| col(&format!("foreign_lambda_{k}")))
        .collect();
    let work: Vec<usize> = (1..).map_while(|k| col(&format!("W_{k}"))).collect();
    if lam.is_empty() {
        return Err(format!(
            "{name}: no foreign work columns (a run without [foreign_lambdas])"
        ));
    }
    let (Some(method), Some(params)) = (
        col("softcore_method"),
        (1..=crate::energy_table::SOFTCORE_PARAMETERS)
            .map(|k| col(&format!("softcore_param_{k}")))
            .collect::<Option<Vec<usize>>>(),
    ) else {
        return Err(format!("{name}: no soft-core method columns"));
    };
    if lam.len() != work.len() {
        return Err(format!(
            "{name}: foreign_lambda and W columns differ in number"
        ));
    }
    let real = |r: &[String], i: usize, line: usize| -> Result<f64, String> {
        r.get(i)
            .and_then(|v| v.parse::<f64>().ok())
            .ok_or_else(|| format!("{name}: line {line}: bad value in column {}", head[i]))
    };
    let mut runs: Vec<RunSamples> = Vec::new();
    let mut index: BTreeMap<String, usize> = BTreeMap::new();
    for (i, r) in rows.iter().enumerate() {
        let line = i + 2;
        if r.len() != head.len() {
            return Err(format!(
                "{name}: line {line}: {} fields, header has {}",
                r.len(),
                head.len()
            ));
        }
        let st: (u64, u64) = match (r[part].parse(), r[step].parse()) {
            (Ok(p), Ok(s)) => (p, s),
            _ => return Err(format!("{name}: line {line}: bad part or step")),
        };
        let parameters = params
            .iter()
            .filter(|&&c| !r[c].is_empty())
            .map(|&c| real(r, c, line))
            .collect::<Result<Vec<_>, _>>()?;
        let src = [real(r, l1, line)?, real(r, l2, line)?];
        // A run with fewer targets than the table leaves the surplus
        // columns empty (specifications/foreign-work-table.md, amendment 1).
        let (mut targets, mut w) = (Vec::new(), Vec::new());
        for (&cl, &cw) in lam.iter().zip(&work) {
            match (r[cl].is_empty(), r[cw].is_empty()) {
                (true, true) => {}
                (false, false) => {
                    targets.push(real(r, cl, line)?);
                    w.push(real(r, cw, line)?);
                }
                _ => {
                    return Err(format!(
                        "{name}: line {line}: {} and {} must both be empty or both be set",
                        head[cl], head[cw]
                    ));
                }
            }
        }
        if targets.is_empty() {
            return Err(format!(
                "{name}: line {line}: no foreign target in this row"
            ));
        }
        let k = *index.entry(r[run].clone()).or_insert_with(|| {
            runs.push(RunSamples {
                run: r[run].clone(),
                method: r[method].clone(),
                parameters: parameters.clone(),
                source_lambda1: src[0],
                source_lambda2: src[1],
                targets: targets.clone(),
                steps: Vec::new(),
                works: Vec::new(),
            });
            runs.len() - 1
        });
        let s = &mut runs[k];
        if (src[0] - s.source_lambda1).abs() > LAMBDA_ATOL
            || (src[1] - s.source_lambda2).abs() > LAMBDA_ATOL
        {
            return Err(format!(
                "{name}: run {}: source lambda changed within one run",
                s.run
            ));
        }
        if r[method] != s.method || parameters != s.parameters {
            return Err(format!(
                "{name}: run {}: soft-core method or parameters changed",
                s.run
            ));
        }
        if targets != s.targets {
            return Err(format!("{name}: run {}: target lambdas changed", s.run));
        }
        if s.steps.last().is_some_and(|&last| st <= last) {
            return Err(format!(
                "{name}: run {}: (part, step) must increase strictly (rows written twice?)",
                s.run
            ));
        }
        s.steps.push(st);
        s.works.push(w);
    }
    for s in &runs {
        check(s).map_err(|e| format!("{name}: run {}: {e}", s.run))?;
    }
    Ok(runs)
}

/// `read_fhe`'s checks of one run.
fn check(s: &RunSamples) -> Result<(), String> {
    let method_ok = (matches!(s.method.as_str(), "gapsys" | "beutler") && !s.parameters.is_empty())
        || (s.method == "none" && s.parameters.is_empty());
    if !method_ok || s.parameters.iter().any(|p| !p.is_finite()) {
        return Err("invalid soft-core method metadata".into());
    }
    let t = &s.targets;
    if t.iter().any(|v| !v.is_finite() || !(0.0..=1.0).contains(v)) {
        return Err("target lambdas must be finite and in [0, 1]".into());
    }
    let mut sorted = t.clone();
    sorted.sort_by(f64::total_cmp);
    if sorted.windows(2).any(|w| w[1] - w[0] <= LAMBDA_ATOL) {
        return Err("duplicate target lambdas".into());
    }
    if s.works.iter().flatten().any(|v| !v.is_finite()) {
        return Err("non-finite foreign work value".into());
    }
    let (a, b) = (s.source_lambda1, s.source_lambda2);
    if !(0.0..=1.0).contains(&a) || !(0.0..=1.0).contains(&b) || ((a + b) - 1.0).abs() > LAMBDA_ATOL
    {
        return Err("source lambdas must be in [0, 1] and sum to one".into());
    }
    let own = s
        .work_to(b)
        .map_err(|_| "missing source lambda target column")?;
    if own.iter().any(|w| w.abs() > 1e-7) {
        return Err("source-to-source work must be zero".into());
    }
    Ok(())
}

/// `np.logaddexp(0, x)`.
fn softplus(x: f64) -> f64 {
    if x > 0.0 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

/// `scipy.special.logsumexp`.
fn logsumexp(v: impl Iterator<Item = f64> + Clone) -> f64 {
    let m = v.clone().fold(f64::NEG_INFINITY, f64::max);
    if !m.is_finite() {
        return m;
    }
    m + v.map(|x| (x - m).exp()).sum::<f64>().ln()
}

/// SciPy's `brentq` (`scipy/optimize/Zeros/brentq.c`) with its defaults
/// `xtol = 2e-12`, `rtol = 4 eps`, `maxiter = 100`.
fn brentq(f: impl Fn(f64) -> f64, xa: f64, xb: f64) -> Result<f64, String> {
    let (xtol, rtol) = (2e-12, 4.0 * f64::EPSILON);
    let (mut xpre, mut xcur) = (xa, xb);
    let (mut fpre, mut fcur) = (f(xpre), f(xcur));
    let (mut xblk, mut fblk, mut spre, mut scur) = (0.0, 0.0, 0.0, 0.0);
    if fpre == 0.0 {
        return Ok(xpre);
    }
    if fcur == 0.0 {
        return Ok(xcur);
    }
    if fpre.signum() == fcur.signum() {
        return Err("f(a) and f(b) must have different signs".into());
    }
    for _ in 0..100 {
        if fpre != 0.0 && fcur != 0.0 && fpre.signum() != fcur.signum() {
            xblk = xpre;
            fblk = fpre;
            spre = xcur - xpre;
            scur = spre;
        }
        if fblk.abs() < fcur.abs() {
            xpre = xcur;
            xcur = xblk;
            xblk = xpre;
            fpre = fcur;
            fcur = fblk;
            fblk = fpre;
        }
        let delta = (xtol + rtol * xcur.abs()) / 2.0;
        let sbis = (xblk - xcur) / 2.0;
        if fcur == 0.0 || sbis.abs() < delta {
            return Ok(xcur);
        }
        if spre.abs() > delta && fcur.abs() < fpre.abs() {
            let stry = if xpre == xblk {
                // interpolate
                -fcur * (xcur - xpre) / (fcur - fpre)
            } else {
                // extrapolate
                let dpre = (fpre - fcur) / (xpre - xcur);
                let dblk = (fblk - fcur) / (xblk - xcur);
                -fcur * (fblk * dblk - fpre * dpre) / (dblk * dpre * (fblk - fpre))
            };
            if 2.0 * stry.abs() < spre.abs().min(3.0 * sbis.abs() - delta) {
                // good short step
                spre = scur;
                scur = stry;
            } else {
                // bisect
                spre = sbis;
                scur = sbis;
            }
        } else {
            spre = sbis;
            scur = sbis;
        }
        xpre = xcur;
        fpre = fcur;
        if scur.abs() > delta {
            xcur += scur;
        } else {
            xcur += if sbis > 0.0 { delta } else { -delta };
        }
        fcur = f(xcur);
    }
    Err("BAR did not converge in 100 iterations".into())
}

/// `_bar_delta_f`: count-corrected BAR (kcal/mol).
pub fn bar_delta_f(forward: &[f64], reverse: &[f64], beta: f64) -> Result<f64, String> {
    let wf: Vec<f64> = forward.iter().map(|w| beta * w).collect();
    let wr: Vec<f64> = reverse.iter().map(|w| beta * w).collect();
    if !wf.iter().chain(&wr).all(|v| v.is_finite()) {
        return Err("reduced foreign work is non-finite".into());
    }
    let c = (forward.len() as f64 / reverse.len() as f64).ln();
    let objective = |df: f64| {
        logsumexp(wf.iter().map(|&w| -softplus(w - df + c)))
            - logsumexp(wr.iter().map(|&w| -softplus(w + df - c)))
    };
    let min = |v: &[f64]| v.iter().copied().fold(f64::INFINITY, f64::min);
    let max = |v: &[f64]| v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let lo = min(&wf).min(-max(&wr));
    let hi = max(&wf).max(-min(&wr));
    if lo == hi {
        return Ok(lo / beta);
    }
    Ok(brentq(objective, lo, hi)? / beta)
}

/// `_fermi_weights`.
fn fermi(x: f64) -> f64 {
    if x >= 0.0 {
        (-x).exp() / (1.0 + (-x).exp())
    } else {
        1.0 / (1.0 + x.exp())
    }
}

/// `_weight_ess`.
fn ess(w: &[f64]) -> f64 {
    let d: f64 = w.iter().map(|x| x * x).sum();
    if d == 0.0 {
        0.0
    } else {
        w.iter().sum::<f64>().powi(2) / d
    }
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

/// One adjacent window pair (`analyze_fhe`'s `adjacent` rows).
#[derive(Debug, Clone, PartialEq)]
pub struct Adjacent {
    pub lambda2_i: f64,
    pub lambda2_j: f64,
    pub frames_forward: usize,
    pub frames_reverse: usize,
    pub delta_g_kcal: f64,
    pub cumulative_delta_g_kcal: f64,
    pub mean_forward_work_kcal: f64,
    pub mean_reverse_work_kcal: f64,
    pub overlap_gap_kt: f64,
    pub fermi_acceptance_forward: f64,
    pub fermi_acceptance_reverse: f64,
    pub fermi_ess_forward: f64,
    pub fermi_ess_reverse: f64,
    pub bar_residual: f64,
    pub poor_overlap: bool,
}

/// `analyze_fhe`'s result.
#[derive(Debug, Clone, PartialEq)]
pub struct Analysis {
    pub softcore_method: String,
    pub softcore_parameters: Vec<f64>,
    pub temperature: f64,
    pub beta: f64,
    pub skip: usize,
    pub stride: usize,
    pub windows: Vec<f64>,
    /// The run labels of each window.
    pub runs: Vec<Vec<String>>,
    pub total_delta_g_kcal: f64,
    pub adjacent: Vec<Adjacent>,
}

/// `analyze_fhe`: BAR between adjacent source windows, after discarding
/// `skip` initial frames of every run and keeping every `stride`-th.
pub fn analyze(
    runs: &[RunSamples],
    temperature: f64,
    skip: usize,
    stride: usize,
) -> Result<Analysis, String> {
    if !temperature.is_finite() || temperature <= 0.0 {
        return Err("temperature must be positive".into());
    }
    if stride < 1 {
        return Err("stride must be positive".into());
    }
    let beta = 1.0 / (KB_KCAL * temperature);
    if runs
        .iter()
        .any(|r| r.method != runs[0].method || r.parameters != runs[0].parameters)
    {
        return Err(
            "cannot combine different softcore methods/parameters (rows of more than one \
             soft-core setup)"
                .into(),
        );
    }
    let mut seen = std::collections::BTreeSet::new();
    // Grouped by exact source λ2, as the Python dict is.
    let mut grouped: Vec<(f64, Vec<RunSamples>)> = Vec::new();
    for r in runs {
        if !seen.insert(r.run.clone()) {
            return Err(format!("duplicate run: {}", r.run));
        }
        let mut s = r.clone();
        let keep: Vec<usize> = (skip..s.works.len()).step_by(stride).collect();
        s.works = keep.iter().map(|&i| s.works[i].clone()).collect();
        s.steps = keep.iter().map(|&i| s.steps[i]).collect();
        if s.works.is_empty() {
            return Err(format!(
                "{}: no frames remain after skip={skip}, stride={stride}",
                s.run
            ));
        }
        match grouped.iter_mut().find(|(l, _)| *l == s.source_lambda2) {
            Some((_, v)) => v.push(s),
            None => grouped.push((s.source_lambda2, vec![s])),
        }
    }
    if grouped.len() < 2 {
        return Err("BAR needs at least two source lambda windows".into());
    }
    grouped.sort_by(|a, b| a.0.total_cmp(&b.0));
    let windows: Vec<f64> = grouped.iter().map(|g| g.0).collect();
    for (_, samples) in &grouped {
        for s in samples {
            for &t in &s.targets {
                if !windows.iter().any(|w| (w - t).abs() <= LAMBDA_ATOL) {
                    return Err(format!(
                        "{}: missing source window for target lambda2={t}",
                        s.run
                    ));
                }
            }
        }
    }
    let mut adjacent = Vec::new();
    let mut cumulative = 0.0;
    for pair in grouped.windows(2) {
        let ((li, si), (lj, sj)) = (&pair[0], &pair[1]);
        let mut wf = Vec::new();
        for s in si {
            wf.extend(s.work_to(*lj)?);
        }
        let mut wr = Vec::new();
        for s in sj {
            wr.extend(s.work_to(*li)?);
        }
        let dg = bar_delta_f(&wf, &wr, beta)?;
        cumulative += dg;
        let (mf, mr) = (mean(&wf), mean(&wr));
        let c = (wf.len() as f64 / wr.len() as f64).ln();
        let pf: Vec<f64> = wf.iter().map(|w| fermi(beta * (w - dg) + c)).collect();
        let pr: Vec<f64> = wr.iter().map(|w| fermi(beta * (w + dg) - c)).collect();
        let (af, ar) = (mean(&pf), mean(&pr));
        let gap = beta * (mf + mr);
        adjacent.push(Adjacent {
            lambda2_i: *li,
            lambda2_j: *lj,
            frames_forward: wf.len(),
            frames_reverse: wr.len(),
            delta_g_kcal: dg,
            cumulative_delta_g_kcal: cumulative,
            mean_forward_work_kcal: mf,
            mean_reverse_work_kcal: mr,
            overlap_gap_kt: gap,
            fermi_acceptance_forward: af,
            fermi_acceptance_reverse: ar,
            fermi_ess_forward: ess(&pf),
            fermi_ess_reverse: ess(&pr),
            bar_residual: (pf.iter().sum::<f64>() - pr.iter().sum::<f64>())
                / (wf.len() + wr.len()) as f64,
            poor_overlap: gap.abs() > 2.0 || af.min(ar) < 0.05,
        });
    }
    Ok(Analysis {
        softcore_method: runs[0].method.clone(),
        softcore_parameters: runs[0].parameters.clone(),
        temperature,
        beta,
        skip,
        stride,
        windows,
        runs: grouped
            .iter()
            .map(|(_, v)| v.iter().map(|s| s.run.clone()).collect())
            .collect(),
        total_delta_g_kcal: cumulative,
        adjacent,
    })
}

fn num(v: f64) -> String {
    if v.is_finite() {
        format!("{v:?}")
    } else {
        "null".into()
    }
}

fn string(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// The CSV columns (`analyze_fhe`'s `adjacent` keys, in its order).
pub const COLUMNS: [&str; 16] = [
    "lambda2_i",
    "lambda2_j",
    "frames",
    "frames_forward",
    "frames_reverse",
    "delta_g_kcal",
    "cumulative_delta_g_kcal",
    "mean_forward_work_kcal",
    "mean_reverse_work_kcal",
    "overlap_gap_kT",
    "fermi_acceptance_forward",
    "fermi_acceptance_reverse",
    "fermi_ess_forward",
    "fermi_ess_reverse",
    "bar_residual",
    "poor_overlap",
];

impl Adjacent {
    fn values(&self, boolean: (&str, &str)) -> [String; 16] {
        [
            num(self.lambda2_i),
            num(self.lambda2_j),
            self.frames_forward.to_string(),
            self.frames_forward.to_string(),
            self.frames_reverse.to_string(),
            num(self.delta_g_kcal),
            num(self.cumulative_delta_g_kcal),
            num(self.mean_forward_work_kcal),
            num(self.mean_reverse_work_kcal),
            num(self.overlap_gap_kt),
            num(self.fermi_acceptance_forward),
            num(self.fermi_acceptance_reverse),
            num(self.fermi_ess_forward),
            num(self.fermi_ess_reverse),
            num(self.bar_residual),
            (if self.poor_overlap {
                boolean.0
            } else {
                boolean.1
            })
            .to_string(),
        ]
    }
}

impl Analysis {
    /// Windows with poor overlap.
    pub fn poor_windows(&self) -> usize {
        self.adjacent.iter().filter(|a| a.poor_overlap).count()
    }

    /// The JSON document (`analyze_fhe`'s keys; `runs` lists each
    /// window's run labels).
    pub fn to_json(&self) -> String {
        let list = |v: &[f64]| v.iter().map(|&x| num(x)).collect::<Vec<_>>().join(", ");
        let runs = self
            .runs
            .iter()
            .map(|r| {
                let names: Vec<String> = r.iter().map(|s| string(s)).collect();
                format!("[{}]", names.join(", "))
            })
            .collect::<Vec<_>>()
            .join(", ");
        let rows = self
            .adjacent
            .iter()
            .map(|a| {
                let fields: Vec<String> = COLUMNS
                    .iter()
                    .zip(a.values(("true", "false")))
                    .map(|(k, v)| format!("      \"{k}\": {v}"))
                    .collect();
                format!("    {{\n{}\n    }}", fields.join(",\n"))
            })
            .collect::<Vec<_>>()
            .join(",\n");
        format!(
            "{{\n  \"format\": \"rustfep energy table\",\n  \"softcore_method\": {},\n  \
             \"softcore_parameters\": [{}],\n  \"temperature_K\": {},\n  \
             \"beta_per_kcal\": {},\n  \"frame_selection\": {{\"skip\": {}, \"stride\": {}}},\n  \
             \"windows\": [{}],\n  \"runs\": [{}],\n  \"total_delta_g_kcal\": {},\n  \
             \"poor_windows\": {},\n  \"adjacent\": [\n{}\n  ]\n}}\n",
            string(&self.softcore_method),
            list(&self.softcore_parameters),
            num(self.temperature),
            num(self.beta),
            self.skip,
            self.stride,
            list(&self.windows),
            runs,
            num(self.total_delta_g_kcal),
            self.poor_windows(),
            rows
        )
    }

    /// The CSV of the adjacent pairs (`analyze_fhe`'s `write_results`).
    pub fn to_csv(&self) -> String {
        let mut out = COLUMNS.join(",") + "\n";
        for a in &self.adjacent {
            out.push_str(&a.values(("True", "False")).join(","));
            out.push('\n');
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bar_of_symmetric_gaussian_works_is_zero() {
        // Forward and reverse works mirror each other: ΔG = 0 exactly.
        let wf: Vec<f64> = (0..50).map(|i| 0.5 + 0.01 * f64::from(i)).collect();
        let wr = wf.clone();
        let dg = bar_delta_f(&wf, &wr, 1.0).unwrap();
        assert!(dg.abs() < 1e-11, "{dg}");
    }

    const HEAD: &str = "run,part,step,lambda_1,lambda_2,softcore_method,softcore_param_1,\
                        softcore_param_2,softcore_param_3,foreign_lambda_1,foreign_lambda_2,W_1,W_2\n";

    /// A minimal table: `rows` of (run, step, λ2, works) with targets 0, 1,
    /// part 1, Gapsys (0.5, 1.0, 1.0).
    fn table(rows: &[(&str, u64, f64, [f64; 2])]) -> String {
        let mut t = String::from(HEAD);
        for (run, step, l2, w) in rows {
            t.push_str(&format!(
                "{run},1,{step},{:?},{l2:?},gapsys,0.5,1.0,1.0,0.0,1.0,{:?},{:?}\n",
                1.0 - l2,
                w[0],
                w[1]
            ));
        }
        t
    }

    fn two_windows() -> Vec<(&'static str, u64, f64, [f64; 2])> {
        vec![
            ("a", 10, 0.0, [0.0, 1.0]),
            ("a", 20, 0.0, [0.0, 1.2]),
            ("b", 10, 1.0, [-0.9, 0.0]),
            ("b", 20, 1.0, [-1.1, 0.0]),
        ]
    }

    #[test]
    fn reads_and_analyses_a_table() {
        let runs = read_table(&table(&two_windows()), "t").unwrap();
        assert_eq!(runs.len(), 2);
        let a = analyze(&runs, 298.0, 0, 1).unwrap();
        assert_eq!(a.windows, vec![0.0, 1.0]);
        assert_eq!(a.runs, vec![vec!["a".to_string()], vec!["b".to_string()]]);
        assert_eq!(a.adjacent[0].frames_forward, 2);
        assert!(a.to_json().contains("\"total_delta_g_kcal\""));
        assert!(a.to_csv().starts_with("lambda2_i,lambda2_j,frames,"));
    }

    #[test]
    fn refusals_of_analyze_fhe() {
        let err = |rows: &[(&str, u64, f64, [f64; 2])], skip: usize| -> String {
            read_table(&table(rows), "t")
                .and_then(|r| analyze(&r, 298.0, skip, 1))
                .expect_err("refused")
        };
        // fewer than two windows
        assert!(err(&two_windows()[..2], 0).contains("at least two"));
        // source λ changing within one run
        let mut r = two_windows();
        r[1].2 = 0.5;
        assert!(err(&r, 0).contains("source lambda changed"));
        // non-zero source→source work
        let mut r = two_windows();
        r[0].3[0] = 1e-3;
        assert!(err(&r, 0).contains("source-to-source"));
        // a run appended twice (steps not increasing)
        let mut r = two_windows();
        r.push(("a", 10, 0.0, [0.0, 1.0]));
        assert!(err(&r, 0).contains("increase strictly"));
        // no method metadata
        let t = table(&two_windows()).replace(",gapsys,", ",,");
        assert!(read_table(&t, "t").unwrap_err().contains("method metadata"));
        // no frames left after skip
        assert!(err(&two_windows(), 2).contains("no frames remain"));
        // a target without a source window
        let mut r = two_windows();
        r.retain(|x| x.0 == "a");
        r.push(("c", 10, 0.5, [0.0, 0.0]));
        let e = read_table(&table(&r), "t").expect_err("missing source column");
        assert!(e.contains("missing source lambda target column"), "{e}");
        let t = table(&two_windows())
            .replace("foreign_lambda_2", "foreign_lambda_2,foreign_lambda_3")
            .replace("W_1", "W_3,W_1");
        assert!(read_table(&t, "t").is_err());
        // a table of a linear run
        assert!(
            read_table("run,part,step,lambda_1,lambda_2\nx,1,1,1.0,0.0\n", "t")
                .unwrap_err()
                .contains("no foreign work columns")
        );
    }

    #[test]
    fn parts_concatenate_and_methods_do_not_mix() {
        // Run "a" in two parts (steps restart at 10) equals one part.
        let one = table(&[
            ("a", 10, 0.0, [0.0, 1.0]),
            ("a", 20, 0.0, [0.0, 1.2]),
            ("a", 30, 0.0, [0.0, 0.7]),
            ("b", 10, 1.0, [-0.9, 0.0]),
            ("b", 20, 1.0, [-1.1, 0.0]),
        ]);
        let two = one.replacen("a,1,30,", "a,2,10,", 1);
        assert_ne!(one, two);
        let run = |t: &str, skip| analyze(&read_table(t, "t").unwrap(), 298.0, skip, 1).unwrap();
        for skip in [0, 1] {
            let (x, y) = (run(&one, skip), run(&two, skip));
            assert_eq!(x.adjacent, y.adjacent);
            assert_eq!(x.total_delta_g_kcal, y.total_delta_g_kcal);
        }
        assert_eq!(run(&one, 0).softcore_method, "gapsys");
        // Part 2 before part 1: refused.
        let bad = one.replacen("a,1,10,", "a,2,10,", 1);
        assert!(read_table(&bad, "t").unwrap_err().contains("must increase"));
        // Another parameter set in another run: refused by the analysis.
        let mixed = one.replace("b,1,20,0.0,1.0,gapsys,0.5,", "b,1,20,0.0,1.0,gapsys,0.6,");
        assert!(read_table(&mixed, "t").unwrap_err().contains("changed"));
        let mixed = one.replace(
            ",gapsys,0.5,1.0,1.0,0.0,1.0,-",
            ",beutler,0.5,0.3,,0.0,1.0,-",
        );
        let runs = read_table(&mixed, "t").unwrap();
        assert_eq!(runs[1].parameters, vec![0.5, 0.3]);
        let e = analyze(&runs, 298.0, 0, 1).unwrap_err();
        assert!(e.contains("cannot combine"), "{e}");
    }

    #[test]
    fn missing_target_window() {
        let mut t = String::from(
            "run,part,step,lambda_1,lambda_2,softcore_method,softcore_param_1,softcore_param_2,\
             softcore_param_3,foreign_lambda_1,foreign_lambda_2,foreign_lambda_3,W_1,W_2,W_3\n",
        );
        t.push_str("a,1,1,1.0,0.0,gapsys,0.5,1.0,1.0,0.0,0.5,1.0,0.0,0.4,1.0\n");
        t.push_str("b,1,1,0.0,1.0,gapsys,0.5,1.0,1.0,0.0,0.5,1.0,-1.0,-0.5,0.0\n");
        let runs = read_table(&t, "t").unwrap();
        let e = analyze(&runs, 298.0, 0, 1).unwrap_err();
        assert!(
            e.contains("missing source window for target lambda2=0.5"),
            "{e}"
        );
    }

    #[test]
    fn bar_of_constant_works() {
        // W_f = a, W_r = -a for every frame: ΔG = a.
        let dg = bar_delta_f(&[1.25; 10], &[-1.25; 10], 1.7).unwrap();
        assert_eq!(dg, 1.25);
    }
}
