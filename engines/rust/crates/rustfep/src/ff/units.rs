//! Physical quantities as written in SMIRNOFF files, e.g.
//! `"1.0 * angstrom**-2 * mole**-1 * kilocalorie"`.
//!
//! The grammar is a product/quotient of a number and unit names with
//! optional signed integer powers (`**`), with parentheses. Values are
//! converted to rustFEP's units: Å, kcal, mol, radian, e, dalton, ps.
//! Nothing is ever evaluated as code.

/// Exponents of the base dimensions:
/// length (Å), energy (kcal), amount (mol), angle (rad), charge (e),
/// mass (Da), time (ps).
pub type Dim = [i32; 7];

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Quantity {
    /// Value in the base units of [`Dim`].
    pub value: f64,
    pub dim: Dim,
}

const DIMLESS: Dim = [0; 7];

fn unit(name: &str) -> Option<(f64, Dim)> {
    let ang = [1, 0, 0, 0, 0, 0, 0];
    let kcal = [0, 1, 0, 0, 0, 0, 0];
    let mol = [0, 0, 1, 0, 0, 0, 0];
    let rad = [0, 0, 0, 1, 0, 0, 0];
    let e = [0, 0, 0, 0, 1, 0, 0];
    let da = [0, 0, 0, 0, 0, 1, 0];
    let ps = [0, 0, 0, 0, 0, 0, 1];
    let per_mol = |d: Dim| {
        let mut d = d;
        d[2] -= 1;
        d
    };
    let name = name.trim();
    let base = name
        .strip_suffix('s')
        .filter(|b| unit(b).is_some() && !name.ends_with("ss"));
    Some(match name {
        "angstrom" => (1.0, ang),
        "nanometer" | "nanometre" | "nm" => (10.0, ang),
        "picometer" => (0.01, ang),
        "kilocalorie" | "kcal" => (1.0, kcal),
        "calorie" | "cal" => (1.0e-3, kcal),
        "kilojoule" | "kJ" => (1.0 / 4.184, kcal),
        "joule" | "J" => (1.0e-3 / 4.184, kcal),
        "kilocalorie_per_mole" | "kilocalories_per_mole" => (1.0, per_mol(kcal)),
        "kilojoule_per_mole" | "kilojoules_per_mole" => (1.0 / 4.184, per_mol(kcal)),
        "mole" | "mol" => (1.0, mol),
        "radian" | "rad" => (1.0, rad),
        "degree" | "deg" => (std::f64::consts::PI / 180.0, rad),
        "elementary_charge" | "e" => (1.0, e),
        "dalton" | "amu" | "atomic_mass_unit" => (1.0, da),
        "gram" => (6.022_140_76e23, da), // per particle, only via gram/mole
        "picosecond" | "ps" => (1.0, ps),
        "femtosecond" | "fs" => (1.0e-3, ps),
        "nanosecond" | "ns" => (1.0e3, ps),
        "dimensionless" => (1.0, DIMLESS),
        _ => return base.and_then(unit),
    })
}

struct Parser<'a> {
    s: &'a [u8],
    p: usize,
}

impl Parser<'_> {
    fn ws(&mut self) {
        while self.p < self.s.len() && self.s[self.p].is_ascii_whitespace() {
            self.p += 1;
        }
    }
    fn peek(&mut self) -> Option<u8> {
        self.ws();
        self.s.get(self.p).copied()
    }
    fn eat(&mut self, t: &str) -> bool {
        self.ws();
        if self.s[self.p..].starts_with(t.as_bytes()) {
            self.p += t.len();
            true
        } else {
            false
        }
    }
    fn err(&self, m: &str) -> String {
        format!(
            "unit expression '{}': {m} at column {}",
            String::from_utf8_lossy(self.s),
            self.p + 1
        )
    }
    // expr := factor (('*' | '/') factor)*
    fn expr(&mut self) -> Result<Quantity, String> {
        let mut q = self.factor()?;
        loop {
            if self.eat("**") {
                return Err(self.err("misplaced '**'"));
            } else if self.eat("*") {
                q = mul(q, self.factor()?, 1);
            } else if self.eat("/") {
                q = mul(q, self.factor()?, -1);
            } else {
                return Ok(q);
            }
        }
    }
    // factor := primary ('**' int)?
    fn factor(&mut self) -> Result<Quantity, String> {
        let q = self.primary()?;
        if self.eat("**") {
            self.ws();
            let start = self.p;
            if matches!(self.s.get(self.p), Some(b'-' | b'+')) {
                self.p += 1;
            }
            while self.p < self.s.len() && self.s[self.p].is_ascii_digit() {
                self.p += 1;
            }
            let n: i32 = std::str::from_utf8(&self.s[start..self.p])
                .unwrap()
                .parse()
                .map_err(|_| self.err("expected an integer power"))?;
            let mut dim = q.dim;
            dim.iter_mut().for_each(|d| *d *= n);
            return Ok(Quantity {
                value: q.value.powi(n),
                dim,
            });
        }
        Ok(q)
    }
    fn primary(&mut self) -> Result<Quantity, String> {
        match self.peek() {
            Some(b'(') => {
                self.p += 1;
                let q = self.expr()?;
                if !self.eat(")") {
                    return Err(self.err("expected ')'"));
                }
                Ok(q)
            }
            Some(c) if c.is_ascii_digit() || c == b'.' || c == b'-' || c == b'+' => {
                let start = self.p;
                self.p += 1;
                while self.p < self.s.len() {
                    let c = self.s[self.p];
                    let exp_sign =
                        matches!(c, b'-' | b'+') && matches!(self.s[self.p - 1], b'e' | b'E');
                    if c.is_ascii_digit() || c == b'.' || c == b'e' || c == b'E' || exp_sign {
                        self.p += 1;
                    } else {
                        break;
                    }
                }
                let text = std::str::from_utf8(&self.s[start..self.p]).unwrap();
                let value: f64 = text.parse().map_err(|_| self.err("bad number"))?;
                Ok(Quantity {
                    value,
                    dim: DIMLESS,
                })
            }
            Some(c) if c.is_ascii_alphabetic() || c == b'_' => {
                let start = self.p;
                while self.p < self.s.len()
                    && (self.s[self.p].is_ascii_alphanumeric() || self.s[self.p] == b'_')
                {
                    self.p += 1;
                }
                let name = std::str::from_utf8(&self.s[start..self.p]).unwrap();
                let (value, dim) =
                    unit(name).ok_or_else(|| self.err(&format!("unknown unit '{name}'")))?;
                Ok(Quantity { value, dim })
            }
            _ => Err(self.err("expected a number, unit or '('")),
        }
    }
}

fn mul(a: Quantity, b: Quantity, sign: i32) -> Quantity {
    let mut dim = a.dim;
    for (d, e) in dim.iter_mut().zip(b.dim) {
        *d += sign * e;
    }
    Quantity {
        value: if sign > 0 {
            a.value * b.value
        } else {
            a.value / b.value
        },
        dim,
    }
}

/// Parse a quantity expression.
pub fn parse(text: &str) -> Result<Quantity, String> {
    let mut p = Parser {
        s: text.as_bytes(),
        p: 0,
    };
    let q = p.expr()?;
    if p.peek().is_some() {
        return Err(p.err("unexpected trailing text"));
    }
    Ok(q)
}

/// Parse `text` and express it in the unit `target` (also an expression),
/// failing if the dimensions differ.
pub fn convert(text: &str, target: &str) -> Result<f64, String> {
    let q = parse(text)?;
    let t = parse(target)?;
    if q.dim != t.dim {
        return Err(format!("'{text}' is not convertible to {target}"));
    }
    Ok(q.value / t.value)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-12 * b.abs().max(1.0)
    }

    #[test]
    fn smirnoff_spellings() {
        let k = convert(
            "1.5 * angstrom**-2 * mole**-1 * kilocalorie",
            "kilocalorie_per_mole/angstrom**2",
        )
        .unwrap();
        assert!(close(k, 1.5));
        let k = convert(
            "2 * kilocalorie_per_mole ** 1 * radian ** -2",
            "kilocalorie/mole/radian**2",
        )
        .unwrap();
        assert!(close(k, 2.0));
        assert!(close(
            convert("180.0 * degree ** 1", "degree").unwrap(),
            180.0
        ));
        assert!(close(
            convert("180.0 * degree ** 1", "radian").unwrap(),
            std::f64::consts::PI
        ));
        assert!(close(convert("0.1 * nanometer", "angstrom").unwrap(), 1.0));
        assert!(close(
            convert("4.184 * kilojoules_per_mole", "kilocalories_per_mole").unwrap(),
            1.0
        ));
        assert!(close(
            convert("-1.0 * elementary_charge ** 1", "elementary_charge").unwrap(),
            -1.0
        ));
        assert!(close(convert("1e-1*nanometer", "angstrom").unwrap(), 1.0));
        // Degrees in inverse-square units.
        let k = convert(
            "1 * kilocalorie/mole/degree**2",
            "kilocalorie/mole/radian**2",
        )
        .unwrap();
        assert!(close(k, (180.0 / std::f64::consts::PI).powi(2)));
    }

    #[test]
    fn rejects_mismatch_and_garbage() {
        assert!(convert("1 * angstrom", "degree").is_err());
        assert!(parse("1 * foo").is_err());
        assert!(parse("1 * angstrom ** x").is_err());
        assert!(parse("__import__('os')").is_err());
        assert!(parse("1 angstrom").is_err());
    }
}
