//! Q's keyword/section file reader (`prmfile.f90`, Q main `ebb00769`).
//!
//! FEP files and qdyn inputs are read through this module. It keeps Q's
//! exact behaviour, which differs from a generic INI parser:
//! - lines are read into 400-character buffers, and getters copy them into
//!   200-character (or caller-sized) buffers, truncating;
//! - `!` starts a comment anywhere. `#` and `*` start one only after
//!   whitespace or at the start of the text. Removing a comment also drops
//!   the text from the last whitespace before it, so `2 2!x` keeps only `2`;
//! - section names are case-insensitive; keys are case-sensitive, except in
//!   [`PrmFile::string_by_key`];
//! - a key search stops at the first line that has no value;
//! - a `{title}` line ends the file;
//! - `find_section` searches from the current section onwards, then wraps.

const WS: [char; 2] = [' ', '\t'];

/// Fortran `character(len)` assignment: truncate or pad with blanks.
pub fn fixed(s: &str, len: usize) -> Vec<char> {
    let mut v: Vec<char> = s.chars().take(len).collect();
    v.resize(len, ' ');
    v
}

/// Fortran `trim` (trailing blanks only, not tabs).
pub fn trim_blanks(chars: &[char]) -> String {
    let end = chars.iter().rposition(|&c| c != ' ').map_or(0, |k| k + 1);
    chars[..end].iter().collect()
}

/// A string as stored in `character(len)` and read back with `trim`.
pub fn fstr(s: &str, len: usize) -> String {
    trim_blanks(&fixed(s, len))
}

/// Q's `upcase` (ASCII letters only).
pub fn upcase(s: &str) -> String {
    s.to_ascii_uppercase()
}

#[derive(Debug, Clone)]
struct Section {
    name: String,
    lines: Vec<String>,
}

/// A loaded keyword file with Q's section cursor.
#[derive(Debug, Clone)]
pub struct PrmFile {
    sections: Vec<Section>,
    current: Option<usize>,
    pos: usize,
}

impl PrmFile {
    /// `prm_open`: load a file's text. `None` where Q's `load` fails (text
    /// before the first section, or an empty section or title heading).
    pub fn open(text: &str) -> Option<PrmFile> {
        let mut sections: Vec<Section> = Vec::new();
        let mut lines: Vec<&str> = text.split('\n').collect();
        if text.ends_with('\n') {
            lines.pop();
        }
        for raw in lines {
            let raw = raw.strip_suffix('\r').unwrap_or(raw);
            // 1-based access to the 400-character buffer.
            let line = fixed(raw, 400);
            let at = |k: usize| line[k - 1];
            let Some(start) = (1..=400).find(|&k| !WS.contains(&at(k))) else {
                continue;
            };
            if matches!(at(start), '!' | '#' | '*') {
                continue;
            }
            if at(start) == '{' {
                let end = line.iter().position(|&c| c == '}').map_or(0, |k| k + 1);
                if end > start + 1 {
                    break;
                }
                return None;
            }
            if at(start) == '[' {
                let end = line.iter().position(|&c| c == ']').map_or(0, |k| k + 1);
                if end <= start + 1 {
                    return None;
                }
                let name: String = line[start..end - 1].iter().collect();
                sections.push(Section {
                    name: upcase(&fstr(&name, 80)),
                    lines: Vec::new(),
                });
                continue;
            }
            let section = sections.last_mut()?;
            let len_trim = line.iter().rposition(|&c| c != ' ').map_or(0, |k| k + 1);
            let mut scan_start = 1;
            let mut comment_start = 0;
            loop {
                let found = (scan_start..=len_trim).find(|&k| matches!(at(k), '!' | '#' | '*'));
                let comment_pos = found.unwrap_or(scan_start - 1);
                if comment_pos > scan_start {
                    if at(comment_pos) == '!' || WS.contains(&at(comment_pos - 1)) {
                        comment_start = comment_pos;
                        break;
                    }
                    scan_start = comment_pos + 1;
                } else {
                    break;
                }
            }
            let end_of_text = if comment_start > 0 {
                let back = (1..comment_start)
                    .rev()
                    .find(|&k| WS.contains(&at(k)))
                    .unwrap_or(0);
                if back >= 2 {
                    back - 1
                } else {
                    comment_start - 1
                }
            } else {
                len_trim + 1
            };
            let text: String = if end_of_text >= start {
                line[start - 1..end_of_text.min(400)].iter().collect()
            } else {
                String::new()
            };
            section.lines.push(text);
        }
        Some(PrmFile {
            current: if sections.is_empty() { None } else { Some(0) },
            sections,
            pos: 0,
        })
    }

    /// `find_section` / `prm_open_section` without a file name.
    pub fn find_section(&mut self, name: &str) -> bool {
        let wanted = upcase(&fstr(name, 80));
        let n = self.sections.len();
        let start = self.current.unwrap_or(n);
        let order = (start..n).chain(0..start.min(n));
        for k in order {
            if self.sections[k].name == wanted {
                self.current = Some(k);
                self.pos = 0;
                return true;
            }
        }
        false
    }

    /// `rewind_section`.
    pub fn rewind_section(&mut self) {
        if self.current.is_none() && !self.sections.is_empty() {
            self.current = Some(0);
        }
        self.pos = 0;
    }

    /// `prm_get_line`: the next line of the current section.
    pub fn get_line(&mut self) -> Option<String> {
        let section = self.sections.get(self.current?)?;
        let line = section.lines.get(self.pos)?.clone();
        self.pos += 1;
        Some(line)
    }

    /// `prm_count`.
    pub fn count(&mut self, name: &str) -> usize {
        if self.find_section(name) {
            self.sections[self.current.unwrap()].lines.len()
        } else {
            0
        }
    }

    /// `prm_max_enum`: largest leading integer over the section's lines,
    /// stopping at the first line without one, and the line count.
    pub fn max_enum(&mut self, name: &str) -> (i64, usize) {
        let mut max = 0;
        if !self.find_section(name) {
            return (0, 0);
        }
        while let Some(v) = self.get_line().and_then(|l| first_int(&fstr(&l, 200))) {
            max = max.max(v);
        }
        self.rewind_section();
        (max, self.sections[self.current.unwrap()].lines.len())
    }

    /// `prm_max_enum2`: as [`Self::max_enum`] over `string int` lines.
    pub fn max_enum2(&mut self, name: &str) -> (i64, usize) {
        let mut max = 0;
        if !self.find_section(name) {
            return (0, 0);
        }
        while let Some((_, v)) = self.string_int(80) {
            max = max.max(v);
        }
        self.rewind_section();
        (max, self.sections[self.current.unwrap()].lines.len())
    }

    /// `get_strings` into `character(key_len)` and `character(value_len)`.
    pub fn get_strings(&mut self, key_len: usize, value_len: usize) -> Option<(String, String)> {
        let line = self.get_line()?;
        let (key, value) = split(&line, 200)?;
        Some((fstr(&key, key_len), fstr(&value, value_len)))
    }

    /// `prm_get_string_int`.
    pub fn string_int(&mut self, key_len: usize) -> Option<(String, i64)> {
        let (key, value) = self.get_strings(key_len, 200)?;
        first_int(&value).map(|v| (key, v))
    }

    /// `prm_get_int_int`.
    pub fn int_int(&mut self) -> Option<(i64, i64)> {
        let line = fstr(&self.get_line()?, 200);
        let v = crate::fortran::Records::single(&line).list_exact(2).ok()?;
        Some((
            crate::fortran::int_kind(&v[0], 4).ok()? as i64,
            crate::fortran::int_kind(&v[1], 4).ok()? as i64,
        ))
    }

    /// `prm_get_integer_by_key` (case-sensitive key).
    pub fn integer_by_key(&mut self, key: &str) -> Option<i64> {
        self.rewind_section();
        while let Some((k, v)) = self.get_strings(80, 200) {
            let value = first_int(&v);
            if k == key && value.is_some() {
                return value;
            }
        }
        None
    }

    /// `prm_get_real8_by_key` (case-sensitive key).
    pub fn real8_by_key(&mut self, key: &str) -> Option<f64> {
        self.rewind_section();
        while let Some((k, v)) = self.get_strings(80, 200) {
            let value = first_real8(&v);
            if k == key && value.is_some() {
                return value;
            }
        }
        None
    }

    /// `prm_get_logical_by_key`: `Ok(None)` if absent, `Err(())` if the
    /// first matching line has a value other than on/ON/1/off/OFF/0.
    #[allow(clippy::result_unit_err)]
    pub fn logical_by_key(&mut self, key: &str) -> Result<Option<bool>, ()> {
        self.rewind_section();
        while let Some((k, v)) = self.get_strings(80, 80) {
            if k == key {
                return match v.as_str() {
                    "on" | "ON" | "1" => Ok(Some(true)),
                    "off" | "OFF" | "0" => Ok(Some(false)),
                    _ => Err(()),
                };
            }
        }
        Ok(None)
    }

    /// `prm_get_string_by_key` (case-insensitive key), value stored in
    /// `character(value_len)`.
    pub fn string_by_key(&mut self, key: &str, value_len: usize) -> Option<String> {
        let wanted = upcase(&fstr(key, 80));
        self.rewind_section();
        while let Some((k, v)) = self.get_strings(80, 80) {
            if upcase(&k) == wanted {
                return Some(fstr(&v, value_len));
            }
        }
        None
    }
}

/// Q's `split` on a line held in `character(len)`: first word and the
/// second word (ending at whitespace or `!`).
pub fn split(text: &str, len: usize) -> Option<(String, String)> {
    let line = fixed(text, len);
    let at = |k: usize| line[k - 1];
    let ws = |k: usize| WS.contains(&at(k));
    let find = |from: usize, pred: &dyn Fn(usize) -> bool| {
        (from..=len).find(|&k| pred(k)).unwrap_or(len + 1)
    };
    let i = find(1, &|k| !ws(k));
    if i >= len {
        return None;
    }
    let key_start = i;
    let i = find(key_start, &|k| ws(k));
    if i >= len {
        return None;
    }
    let key_end = i - 1;
    let i = find(key_end + 2, &|k| !ws(k));
    if i >= len {
        return None;
    }
    let value_start = i;
    let i = find(value_start, &|k| ws(k) || at(k) == '!');
    Some((
        line[key_start - 1..key_end].iter().collect(),
        line[value_start - 1..i - 1].iter().collect(),
    ))
}

/// Q's `splitone`: first word, then the rest of the line up to `!`, `#`
/// or `*` (used by `prm_get_line_by_key`).
pub fn splitone(text: &str, len: usize) -> Option<(String, String)> {
    let line = fixed(text, len);
    let at = |k: usize| line[k - 1];
    let ws = |k: usize| WS.contains(&at(k));
    let find = |from: usize, pred: &dyn Fn(usize) -> bool| {
        (from..=len).find(|&k| pred(k)).unwrap_or(len + 1)
    };
    let i = find(1, &|k| !ws(k));
    if i >= len {
        return None;
    }
    let key_start = i;
    let i = find(key_start, &|k| ws(k));
    if i >= len {
        return None;
    }
    let key_end = i - 1;
    let i = find(key_end + 2, &|k| !ws(k));
    if i >= len {
        return None;
    }
    let value_start = i;
    let i = find(value_start, &|k| matches!(at(k), '!' | '#' | '*'));
    Some((
        line[key_start - 1..key_end].iter().collect(),
        line[value_start - 1..i - 1].iter().collect(),
    ))
}

/// First list-directed default-kind integer of a string, if readable.
pub fn first_int(s: &str) -> Option<i64> {
    let v = crate::fortran::Records::single(s).list_exact(1).ok()?;
    crate::fortran::int_kind(&v[0], 4).ok().map(i64::from)
}

/// First list-directed `real(8)` of a string, if readable.
pub fn first_real8(s: &str) -> Option<f64> {
    let v = crate::fortran::Records::single(s).list_exact(1).ok()?;
    crate::fortran::real8(&v[0]).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn comments_follow_q() {
        let mut p = PrmFile::open("[S]\n1 1 ! c\n2 2!x\n3 3 # c\n4 a#b\n5 *c\n").unwrap();
        assert!(p.find_section("s"));
        let lines: Vec<_> = std::iter::from_fn(|| p.get_line()).collect();
        // Without a comment Q keeps one trailing blank (`len_trim + 1`).
        assert_eq!(lines, ["1 1", "2", "3 3", "4 a#b ", "5"]);
    }

    #[test]
    fn keys_are_case_sensitive_and_stop_at_valueless_lines() {
        let mut p = PrmFile::open("[md]\nSteps 5\nsteps 7\nlone\nstepsize 2\n").unwrap();
        assert!(p.find_section("MD"));
        assert_eq!(p.integer_by_key("steps"), Some(7));
        assert_eq!(p.integer_by_key("stepsize"), None);
        assert_eq!(p.string_by_key("STEPS", 80).as_deref(), Some("5"));
    }

    #[test]
    fn text_before_a_section_fails() {
        assert!(PrmFile::open("2 12\n[atoms]\n").is_none());
    }
}
