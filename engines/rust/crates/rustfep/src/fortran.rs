//! Fortran formatted input as Q's readers use it (gfortran semantics).
//!
//! Q reads its text files with sequential formatted `read` statements. Each
//! statement starts on a new record (line). A list-directed (`fmt=*`) read
//! continues over as many records as it needs and discards the rest of its
//! last record. Fixed formats (`(80i1)`, `(16(a4,1x))`, ...) read
//! fixed-width fields, pad short records with blanks and move to a new
//! record when the format reverts. Reproducing these rules is what makes a
//! file mean the same thing to rustFEP as to Q.
//!
//! Supported list-directed syntax: blank, tab and comma separators, `/`
//! terminator, `r*c` repeat counts, quoted strings and Fortran real
//! exponents (`E`, `D`, `Q`, or a bare signed exponent). Null values (`,,`,
//! `r*`) leave Fortran variables unchanged; rustFEP rejects them instead.

use std::fmt;

/// Error from a Fortran-style read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReadError {
    /// End of file before the statement was satisfied (Fortran `end=`).
    End,
    /// Malformed data for the item type (Fortran `err=`).
    Bad(String),
}

impl fmt::Display for ReadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ReadError::End => write!(f, "unexpected end of file"),
            ReadError::Bad(message) => write!(f, "{message}"),
        }
    }
}

impl std::error::Error for ReadError {}

pub type ReadResult<T> = Result<T, ReadError>;

fn bad<T>(message: impl Into<String>) -> ReadResult<T> {
    Err(ReadError::Bad(message.into()))
}

/// Sequential records of a text file. CRLF and LF both end a record, as in
/// gfortran (verified against Q's reader on a CRLF topology).
#[derive(Debug, Clone)]
pub struct Records {
    lines: Vec<String>,
    pos: usize,
}

impl Records {
    pub fn new(text: &str) -> Self {
        let mut lines: Vec<String> = text
            .split('\n')
            .map(|line| line.strip_suffix('\r').unwrap_or(line).to_string())
            .collect();
        if text.ends_with('\n') || text.is_empty() {
            lines.pop();
        }
        Records { lines, pos: 0 }
    }

    /// One record for an internal read (`read(line, *)`).
    pub fn single(line: &str) -> Self {
        Records {
            lines: vec![line.to_string()],
            pos: 0,
        }
    }

    /// Next record (`read(u, '(a)') line`).
    pub fn line(&mut self) -> ReadResult<&str> {
        let line = self.lines.get(self.pos).ok_or(ReadError::End)?;
        self.pos += 1;
        Ok(line)
    }

    /// Skip one record (`read(u, *)` with no items).
    pub fn skip(&mut self) -> ReadResult<()> {
        self.line().map(|_| ())
    }

    /// List-directed read of up to `count` values. Returns fewer when a `/`
    /// terminates the statement.
    pub fn list(&mut self, count: usize) -> ReadResult<Vec<String>> {
        let mut values = Vec::with_capacity(count);
        if count == 0 {
            return self.skip().map(|_| values);
        }
        let mut at_start = true;
        let mut after_comma = false;
        loop {
            let line = self.line()?.to_string();
            let chars: Vec<char> = line.chars().collect();
            let mut k = 0;
            while k < chars.len() {
                let c = chars[k];
                if c == ' ' || c == '\t' {
                    k += 1;
                } else if c == ',' {
                    if at_start || after_comma {
                        return bad("null values in list-directed input are not supported");
                    }
                    after_comma = true;
                    at_start = false;
                    k += 1;
                } else if c == '/' {
                    return Ok(values);
                } else {
                    let (token, next) = if c == '\'' || c == '"' {
                        quoted(&chars, k)?
                    } else {
                        let start = k;
                        while k < chars.len() && !matches!(chars[k], ' ' | '\t' | ',' | '/') {
                            k += 1;
                        }
                        (chars[start..k].iter().collect::<String>(), k)
                    };
                    k = next;
                    at_start = false;
                    after_comma = false;
                    let (repeat, value) = split_repeat(&token)?;
                    for _ in 0..repeat {
                        values.push(value.clone());
                        if values.len() == count {
                            return Ok(values);
                        }
                    }
                }
            }
        }
    }

    /// Internal list-directed read of up to `count` values that accepts end
    /// of data (`iostat < 0`) after a partial read, as Q's optional fields do.
    pub fn list_upto(&mut self, count: usize) -> ReadResult<Vec<String>> {
        let mut values = Vec::new();
        while values.len() < count {
            let saved = self.clone();
            match self.list(1) {
                Ok(v) if v.len() == 1 => {
                    values.push(v[0].clone());
                    // Continue in the same record: rebuild it without the value.
                    *self = saved.consumed_one();
                }
                Ok(_) => break,
                Err(ReadError::End) => break,
                Err(e) => return Err(e),
            }
        }
        Ok(values)
    }

    /// Copy of these records with the first list value of the current record
    /// removed (helper for `list_upto` on internal records).
    fn consumed_one(mut self) -> Self {
        if let Some(line) = self.lines.get_mut(self.pos) {
            let chars: Vec<char> = line.chars().collect();
            let mut k = 0;
            while k < chars.len() && matches!(chars[k], ' ' | '\t') {
                k += 1;
            }
            if k < chars.len() && chars[k] == ',' {
                k += 1;
            }
            while k < chars.len() && matches!(chars[k], ' ' | '\t') {
                k += 1;
            }
            if k < chars.len() && (chars[k] == '\'' || chars[k] == '"') {
                k = quoted(&chars, k).map_or(chars.len(), |(_, next)| next);
            } else {
                while k < chars.len() && !matches!(chars[k], ' ' | '\t' | ',' | '/') {
                    k += 1;
                }
            }
            *line = chars[k..].iter().collect();
        }
        self
    }

    /// List-directed read that must deliver exactly `count` values.
    pub fn list_exact(&mut self, count: usize) -> ReadResult<Vec<String>> {
        let values = self.list(count)?;
        if values.len() != count {
            return bad("'/' terminated a list-directed read early (unsupported)");
        }
        Ok(values)
    }

    /// `count` values from fixed-width fields of `width` characters followed
    /// by `gap` skipped characters, `per_record` fields per record.
    pub fn fixed_fields(
        &mut self,
        count: usize,
        width: usize,
        gap: usize,
        per_record: usize,
    ) -> ReadResult<Vec<String>> {
        let mut fields = Vec::with_capacity(count);
        while fields.len() < count {
            let chars: Vec<char> = self.line()?.chars().collect();
            let n = per_record.min(count - fields.len());
            for f in 0..n {
                let start = f * (width + gap);
                let field: String = (start..start + width)
                    .map(|k| chars.get(k).copied().unwrap_or(' '))
                    .collect();
                fields.push(field);
            }
        }
        Ok(fields)
    }
}

fn quoted(chars: &[char], start: usize) -> ReadResult<(String, usize)> {
    let quote = chars[start];
    let mut k = start + 1;
    let mut out = String::new();
    loop {
        match chars.get(k) {
            None => return bad("quoted string continues past the record (unsupported)"),
            Some(&c) if c == quote => {
                if chars.get(k + 1) == Some(&quote) {
                    out.push(quote);
                    k += 2;
                } else {
                    return Ok((out, k + 1));
                }
            }
            Some(&c) => {
                out.push(c);
                k += 1;
            }
        }
    }
}

fn split_repeat(token: &str) -> ReadResult<(usize, String)> {
    if let Some(star) = token.find('*') {
        let (count, value) = (&token[..star], &token[star + 1..]);
        if !count.is_empty() && count.bytes().all(|b| b.is_ascii_digit()) {
            let repeat: usize = count
                .parse()
                .map_err(|_| ReadError::Bad(format!("bad repeat count in {token:?}")))?;
            if repeat == 0 {
                return bad(format!("zero repeat count in {token:?}"));
            }
            if value.is_empty() {
                return bad("null values in list-directed input are not supported");
            }
            return Ok((repeat, value.to_string()));
        }
    }
    Ok((1, token.to_string()))
}

/// Fortran integer from a list-directed value.
pub fn int(value: &str) -> ReadResult<i64> {
    let digits = value.strip_prefix(['+', '-']).unwrap_or(value);
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return bad(format!("bad integer {value:?}"));
    }
    value
        .trim_start_matches('+')
        .parse()
        .map_err(|_| ReadError::Bad(format!("integer overflow {value:?}")))
}

/// Integer stored in a Fortran kind with the given number of bytes.
pub fn int_kind(value: &str, bytes: u32) -> ReadResult<i32> {
    let v = int(value)?;
    let limit = 1i64 << (8 * bytes - 1);
    if v < -limit || v >= limit {
        return bad(format!("integer {value:?} overflows integer({bytes})"));
    }
    Ok(v as i32)
}

/// Rewrite a Fortran real literal into Rust float syntax.
fn real_literal(value: &str) -> ReadResult<String> {
    let lower = value.to_ascii_lowercase();
    let unsigned = lower.trim_start_matches(['+', '-']);
    if matches!(unsigned, "inf" | "infinity" | "nan") {
        return Ok(lower);
    }
    let bytes = lower.as_bytes();
    let mut k = usize::from(matches!(bytes.first(), Some(b'+' | b'-')));
    let mut digits = 0;
    let mut dot = false;
    while k < bytes.len() {
        match bytes[k] {
            b'0'..=b'9' => digits += 1,
            b'.' if !dot => dot = true,
            _ => break,
        }
        k += 1;
    }
    if digits == 0 {
        return bad(format!("bad real {value:?}"));
    }
    let mantissa = &lower[..k];
    let rest = &lower[k..];
    let exponent = match rest.as_bytes().first() {
        None => return Ok(mantissa.to_string()),
        Some(b'e' | b'd' | b'q') => &rest[1..],
        Some(b'+' | b'-') => rest,
        Some(_) => return bad(format!("bad real {value:?}")),
    };
    let exp_digits = exponent.strip_prefix(['+', '-']).unwrap_or(exponent);
    if exp_digits.is_empty() || !exp_digits.bytes().all(|b| b.is_ascii_digit()) {
        return bad(format!("bad real exponent {value:?}"));
    }
    Ok(format!("{mantissa}e{exponent}"))
}

/// Fortran `real(8)` from a list-directed value (correctly rounded).
pub fn real8(value: &str) -> ReadResult<f64> {
    real_literal(value)?
        .parse()
        .map_err(|_| ReadError::Bad(format!("bad real {value:?}")))
}

/// Fortran default `REAL` (binary32) from a list-directed value, rounded
/// once from the decimal text as gfortran does.
pub fn real4(value: &str) -> ReadResult<f32> {
    real_literal(value)?
        .parse()
        .map_err(|_| ReadError::Bad(format!("bad real {value:?}")))
}

/// List-directed character value assigned to `character(len)`.
pub fn chars(value: &str, len: usize) -> String {
    value
        .chars()
        .take(len)
        .collect::<String>()
        .trim_end()
        .to_string()
}

/// `I1` field: blanks read as zero.
pub fn i1(field: &str) -> ReadResult<i32> {
    match field {
        " " => Ok(0),
        d if d.len() == 1 && d.as_bytes()[0].is_ascii_digit() => {
            Ok(i32::from(d.as_bytes()[0] - b'0'))
        }
        _ => bad(format!("bad I1 field {field:?}")),
    }
}

/// `L1` field.
pub fn l1(field: &str) -> ReadResult<bool> {
    match field {
        "T" | "t" => Ok(true),
        "F" | "f" => Ok(false),
        _ => bad(format!("bad L1 field {field:?}")),
    }
}

/// gfortran `Fw.d` output of a binary64 value (oracle:
/// `reference/system/qfep/format_cases.txt`). Finite values are rounded
/// correctly to `d` decimals (ties to even on the exact binary value), the
/// sign of negative values (and of negative zero) is kept, the leading zero
/// is dropped when it does not fit, and a field that is still too narrow is
/// filled with `*`. Infinities print as `Infinity` (or `Inf` below 8
/// characters, `-Infinity`/`-Inf` below 9) and NaN as `NaN`.
pub fn f_edit(w: usize, d: usize, x: f64) -> String {
    let body = if x.is_nan() {
        "NaN".to_string()
    } else if x.is_infinite() {
        match (x > 0.0, w) {
            (true, w) if w >= 8 => "Infinity".into(),
            (true, _) => "Inf".into(),
            (false, w) if w >= 9 => "-Infinity".into(),
            (false, _) => "-Inf".into(),
        }
    } else {
        let digits = format!("{:.*}", d, x.abs());
        let sign = if x.is_sign_negative() { "-" } else { "" };
        let full = format!("{sign}{digits}");
        if full.len() > w && digits.starts_with("0.") {
            format!("{sign}{}", &digits[1..])
        } else {
            full
        }
    };
    if body.len() > w {
        "*".repeat(w)
    } else {
        format!("{body:>w$}")
    }
}

/// gfortran `F0.d` output: the minimal width, no leading zero before the
/// point (`.500000`, `-.000000` for a negative value that rounds to zero),
/// the exact value rounded half to even. Non-finite values print as
/// `NaN`, `Infinity` or `-Infinity` (no Q oracle covers them).
pub fn f0_edit(d: usize, x: f64) -> String {
    if !x.is_finite() {
        return f_edit(9, d, x).trim().to_string();
    }
    let digits = format!("{:.*}", d, x.abs());
    let digits = digits.strip_prefix('0').unwrap_or(&digits);
    let sign = if x.is_sign_negative() { "-" } else { "" };
    format!("{sign}{digits}")
}

/// gfortran `ESw.d` (scientific: one non-zero digit before the point)
/// and `Ew.d` (`0.d…` mantissa) output of a finite binary64 value, with a
/// two-digit exponent (`E±dd`, or `±ddd` without the `E` beyond 99), the
/// mantissa rounded correctly; a field too narrow is filled with `*`.
/// Non-finite values print as in [`f_edit`].
pub fn es_edit(w: usize, d: usize, x: f64) -> String {
    exp_edit(w, d, x, true)
}

/// gfortran `Ew.d` output (see [`es_edit`]); the leading `0` is dropped
/// when it does not fit.
pub fn e_edit(w: usize, d: usize, x: f64) -> String {
    exp_edit(w, d, x, false)
}

fn exp_edit(w: usize, d: usize, x: f64, scientific: bool) -> String {
    if !x.is_finite() {
        return f_edit(w, d, x);
    }
    let sign = if x.is_sign_negative() { "-" } else { "" };
    let (mantissa, exp) = if x == 0.0 {
        (format!("0.{}", "0".repeat(d)), 0i32)
    } else if scientific {
        // d digits after the point: d+1 significant digits.
        let t = format!("{:.*e}", d, x.abs());
        let (m, e) = t.split_once('e').unwrap();
        (m.to_string(), e.parse::<i32>().unwrap())
    } else {
        // 0.ddd: d significant digits, exponent one higher.
        let t = format!("{:.*e}", d.saturating_sub(1), x.abs());
        let (m, e) = t.split_once('e').unwrap();
        let digits: String = m.chars().filter(|c| c.is_ascii_digit()).collect();
        (format!("0.{digits}"), e.parse::<i32>().unwrap() + 1)
    };
    let e = if exp.abs() <= 99 {
        format!("E{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs())
    } else {
        format!("{}{:03}", if exp < 0 { '-' } else { '+' }, exp.abs())
    };
    let mut body = format!("{sign}{mantissa}{e}");
    if body.len() > w && !scientific {
        body = format!("{sign}{}{e}", &mantissa[1..]);
    }
    if body.len() > w {
        "*".repeat(w)
    } else {
        format!("{body:>w$}")
    }
}

/// gfortran `Iw` output.
pub fn i_edit(w: usize, k: i64) -> String {
    let s = k.to_string();
    if s.len() > w {
        "*".repeat(w)
    } else {
        format!("{s:>w$}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn list_reads_span_records_and_discard_the_rest() {
        let mut r = Records::new("1 2\n3 4 5 = comment\n6\n");
        assert_eq!(r.list(4).unwrap(), ["1", "2", "3", "4"]);
        assert_eq!(r.list(1).unwrap(), ["6"]);
        assert_eq!(r.list(1), Err(ReadError::End));
    }

    #[test]
    fn separators_repeats_and_terminator() {
        let mut r = Records::new("\t1.5d0, 2*7 'a b' / 9\n");
        assert_eq!(r.list(6).unwrap(), ["1.5d0", "7", "7", "a b"]);
        assert!(Records::new("1,,2").list(3).is_err());
    }

    #[test]
    fn fortran_reals() {
        assert_eq!(real8("1.64D-1").unwrap(), 0.164);
        assert_eq!(real8("-1.373E+00").unwrap(), -1.373);
        assert_eq!(real8("2.5+1").unwrap(), 25.0);
        assert_eq!(real8("5.").unwrap(), 5.0);
        assert_eq!(real8(".5").unwrap(), 0.5);
        assert_eq!(real4("0.1").unwrap(), 0.1f32);
        assert!(real8("=").is_err());
        assert!(real8("1.0e").is_err());
    }

    #[test]
    fn fortran_integers() {
        assert_eq!(int("+12").unwrap(), 12);
        assert!(int("2.1").is_err());
        assert!(int_kind("40000", 2).is_err());
    }

    #[test]
    fn exponent_edits_match_gfortran() {
        // gfortran 15 output of '(es8.1,"|",es14.4,"|",e24.16,"|",e10.3)'.
        let cases: [(f64, &str); 12] = [
            (
                0.001,
                " 1.0E-03|    1.0000E-03|  0.1000000000000000E-02| 0.100E-02",
            ),
            (
                1.0e-3 * 0.999999,
                " 1.0E-03|    1.0000E-03|  0.9999989999999999E-03| 0.100E-02",
            ),
            (
                -1234.56789,
                "-1.2E+03|   -1.2346E+03| -0.1234567890000000E+04|-0.123E+04",
            ),
            (
                0.0,
                " 0.0E+00|    0.0000E+00|  0.0000000000000000E+00| 0.000E+00",
            ),
            (
                5.264924562069794e4,
                " 5.3E+04|    5.2649E+04|  0.5264924562069794E+05| 0.526E+05",
            ),
            (
                -3.3e-120,
                "-3.3-120|   -3.3000-120| -0.3300000000000000-119|-0.330-119",
            ),
            (
                9.99996,
                " 1.0E+01|    1.0000E+01|  0.9999960000000000E+01| 0.100E+02",
            ),
            (
                1.0 / 3.0,
                " 3.3E-01|    3.3333E-01|  0.3333333333333333E+00| 0.333E+00",
            ),
            (
                -2.5e-5,
                "-2.5E-05|   -2.5000E-05| -0.2500000000000000E-04|-0.250E-04",
            ),
            (
                123456789.0,
                " 1.2E+08|    1.2346E+08|  0.1234567890000000E+09| 0.123E+09",
            ),
            (
                0.05,
                " 5.0E-02|    5.0000E-02|  0.5000000000000000E-01| 0.500E-01",
            ),
            (
                7.5,
                " 7.5E+00|    7.5000E+00|  0.7500000000000000E+01| 0.750E+01",
            ),
        ];
        for (x, want) in cases {
            let got = format!(
                "{}|{}|{}|{}",
                es_edit(8, 1, x),
                es_edit(14, 4, x),
                e_edit(24, 16, x),
                e_edit(10, 3, x)
            );
            assert_eq!(got, want, "{x:e}");
        }
        // Exact ties round to even, as gfortran.
        assert_eq!(es_edit(8, 1, 1.25), " 1.2E+00");
        assert_eq!(es_edit(8, 1, 1.35), " 1.4E+00");
        assert_eq!(e_edit(10, 1, 0.125), "   0.1E+00");
        assert_eq!(e_edit(10, 2, -0.125), " -0.12E+00");
    }

    #[test]
    fn crlf_and_fixed_fields() {
        let mut r = Records::new("AB  CD\r\nE\r\n");
        assert_eq!(r.fixed_fields(2, 2, 2, 2).unwrap(), ["AB", "CD"]);
        assert_eq!(r.fixed_fields(2, 2, 0, 2).unwrap(), ["E ", "  "]);
    }
}
