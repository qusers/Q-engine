//! SMARTS parser and backtracking subgraph matcher with RDKit semantics.
//!
//! The supported subset covers every `smirks` in the Sage 2.2.1 and 2.3.0
//! force fields (constrained and unconstrained): atomic numbers `#n`,
//! element symbols, `*`, `a`, `A`, `D<n>`, `X<n>`, `H<n>`, `v<n>`, charges,
//! `r`, `r<n>`, `R`, `R<n>`, `x`, `x<n>`, recursive `$(...)`, the logical
//! operators `!`, `&` (and implicit AND), `,` and `;` with Daylight
//! precedence (`!` > `&`/implicit > `,` > `;`), atom maps, bonds
//! `- = # : ~ @ / \` with the same operators, branches, ring closures and
//! `.`. Chirality, isotopes and ranges are rejected.
//!
//! Semantics follow RDKit's SMARTS grammar (`Code/GraphMol/SmilesParse/
//! smarts.yy`, `smarts.ll`, `Release_2025_09_6`) as interpreted on a
//! molecule prepared by [`Perception`]: `-`, `=`, `#` and `:` compare the
//! bond *type* after MDL aromaticity (aromatic bonds are neither single nor
//! double); an unspecified bond is "single or aromatic"; `r<n>` is the
//! smallest ring size, `R<n>` the number of rings and `x<n>` the number of
//! incident ring bonds in RDKit's symmetrized SSSR; `X` and `H` count
//! explicit hydrogen atoms.

use std::collections::HashSet;

use super::chem::{Molecule, atomic_number};
use super::perception::Perception;

#[derive(Debug, Clone, PartialEq)]
enum Expr<P> {
    Prim(P),
    Not(Box<Expr<P>>),
    And(Box<Expr<P>>, Box<Expr<P>>),
    Or(Box<Expr<P>>, Box<Expr<P>>),
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum AtomPrim {
    Any,
    AtomicNum(u8),
    /// Element symbol: atomic number and aromatic (lowercase) or aliphatic.
    Element(u8, bool),
    Aromatic,
    Aliphatic,
    Degree(u8),
    TotalDegree(u8),
    HCount(u8),
    Valence(u8),
    Charge(i8),
    InRing,
    MinRingSize(u16),
    NumRings(u16),
    HasRingBond,
    RingBondCount(u8),
    Recursive(usize),
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum BondPrim {
    Single,
    Double,
    Triple,
    Aromatic,
    Any,
    Ring,
    SingleOrAromatic,
}

#[derive(Debug, Clone)]
struct Pattern {
    atoms: Vec<Expr<AtomPrim>>,
    maps: Vec<u32>,
    bonds: Vec<(usize, usize, Expr<BondPrim>)>,
    /// For each query atom, its bonds to earlier atoms: (earlier atom, bond).
    back: Vec<Vec<(usize, usize)>>,
}

/// A parsed SMARTS pattern.
#[derive(Debug, Clone)]
pub struct Smarts {
    source: String,
    main: Pattern,
    /// Every recursive `$(...)` sub-pattern at any depth.
    recursive: Vec<Pattern>,
    /// Query atoms with map numbers, sorted by map number.
    tagged: Vec<usize>,
}

impl Smarts {
    pub fn parse(text: &str) -> Result<Smarts, String> {
        let mut recursive = Vec::new();
        let main = Parser::new(text, &mut recursive)
            .pattern()
            .map_err(|e| format!("SMARTS {text:?}: {e}"))?;
        let mut tagged: Vec<usize> = (0..main.atoms.len())
            .filter(|&k| main.maps[k] > 0)
            .collect();
        tagged.sort_by_key(|&k| main.maps[k]);
        if tagged
            .windows(2)
            .any(|w| main.maps[w[0]] == main.maps[w[1]])
        {
            return Err(format!("SMARTS {text:?}: duplicate atom map number"));
        }
        Ok(Smarts {
            source: text.to_string(),
            main,
            recursive,
            tagged,
        })
    }

    pub fn source(&self) -> &str {
        &self.source
    }

    /// Number of atoms with map numbers.
    pub fn n_tagged(&self) -> usize {
        self.tagged.len()
    }

    /// For all embeddings (not uniquified), the molecule atoms matched by the
    /// mapped query atoms in map-number order; duplicate tuples removed,
    /// order of first appearance kept.
    pub fn tagged_matches(&self, mol: &Molecule, p: &Perception) -> Vec<Vec<usize>> {
        let mut ctx = Matcher {
            smarts: self,
            mol,
            p,
            cache: vec![Vec::new(); self.recursive.len()],
        };
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        let tagged = &self.tagged;
        ctx.embed(&self.main, None, &mut |m| {
            let t: Vec<usize> = tagged.iter().map(|&k| m[k]).collect();
            if seen.insert(t.clone()) {
                out.push(t);
            }
            false
        });
        out
    }
}

struct Matcher<'s, 'm> {
    smarts: &'s Smarts,
    mol: &'m Molecule,
    p: &'m Perception,
    /// Recursive pattern × atom: 0 unknown, 1 no, 2 yes.
    cache: Vec<Vec<u8>>,
}

impl<'s> Matcher<'s, '_> {
    /// Enumerate embeddings of `pat`; `f` returns true to stop. Returns true
    /// if stopped.
    fn embed(
        &mut self,
        pat: &'s Pattern,
        root: Option<usize>,
        f: &mut dyn FnMut(&[usize]) -> bool,
    ) -> bool {
        let n = pat.atoms.len();
        if n == 0 {
            return false;
        }
        let mut map = vec![usize::MAX; n];
        let mut used = vec![false; self.mol.atoms.len()];
        self.extend(pat, 0, root, &mut map, &mut used, f)
    }

    fn extend(
        &mut self,
        pat: &'s Pattern,
        k: usize,
        root: Option<usize>,
        map: &mut [usize],
        used: &mut [bool],
        f: &mut dyn FnMut(&[usize]) -> bool,
    ) -> bool {
        if k == pat.atoms.len() {
            return f(map);
        }
        let candidates: Vec<usize> = match pat.back[k].first() {
            Some(&(anchor, _)) => self.p.neighbors[map[anchor]]
                .iter()
                .map(|&(a, _)| a)
                .collect(),
            None if k == 0 && root.is_some() => vec![root.unwrap()],
            None => (0..self.mol.atoms.len()).collect(),
        };
        for a in candidates {
            if used[a] {
                continue;
            }
            let bonds_ok = pat.back[k].iter().all(|&(other, b)| {
                self.p
                    .bond_between(map[other], a)
                    .is_some_and(|mb| self.bond_matches(&pat.bonds[b].2, mb))
            });
            if !bonds_ok || !self.atom_matches(&pat.atoms[k], a) {
                continue;
            }
            map[k] = a;
            used[a] = true;
            let stop = self.extend(pat, k + 1, root, map, used, f);
            used[a] = false;
            map[k] = usize::MAX;
            if stop {
                return true;
            }
        }
        false
    }

    fn bond_matches(&self, e: &Expr<BondPrim>, b: usize) -> bool {
        match e {
            Expr::Prim(prim) => {
                let aromatic = self.p.aromatic_bond[b];
                let order = self.mol.bonds[b].order;
                match prim {
                    BondPrim::Single => !aromatic && order == 1,
                    BondPrim::Double => !aromatic && order == 2,
                    BondPrim::Triple => !aromatic && order == 3,
                    BondPrim::Aromatic => aromatic,
                    BondPrim::Any => true,
                    BondPrim::Ring => self.p.bond_ring_count[b] > 0,
                    BondPrim::SingleOrAromatic => aromatic || order == 1,
                }
            }
            Expr::Not(x) => !self.bond_matches(x, b),
            Expr::And(x, y) => self.bond_matches(x, b) && self.bond_matches(y, b),
            Expr::Or(x, y) => self.bond_matches(x, b) || self.bond_matches(y, b),
        }
    }

    fn atom_matches(&mut self, e: &Expr<AtomPrim>, a: usize) -> bool {
        match e {
            Expr::Prim(prim) => self.prim_matches(*prim, a),
            Expr::Not(x) => !self.atom_matches(x, a),
            Expr::And(x, y) => self.atom_matches(x, a) && self.atom_matches(y, a),
            Expr::Or(x, y) => self.atom_matches(x, a) || self.atom_matches(y, a),
        }
    }

    fn prim_matches(&mut self, prim: AtomPrim, a: usize) -> bool {
        let p = self.p;
        let atom = &self.mol.atoms[a];
        match prim {
            AtomPrim::Any => true,
            AtomPrim::AtomicNum(z) => atom.element == z,
            AtomPrim::Element(z, arom) => atom.element == z && p.aromatic_atom[a] == arom,
            AtomPrim::Aromatic => p.aromatic_atom[a],
            AtomPrim::Aliphatic => !p.aromatic_atom[a],
            AtomPrim::Degree(n) | AtomPrim::TotalDegree(n) => p.degree[a] == n,
            AtomPrim::HCount(n) => p.h_count[a] == n,
            AtomPrim::Valence(n) => p.valence[a] == n,
            AtomPrim::Charge(q) => atom.formal_charge == q,
            AtomPrim::InRing => p.atom_ring_count[a] > 0,
            AtomPrim::MinRingSize(n) => p.min_ring_size[a] == n,
            AtomPrim::NumRings(n) => p.atom_ring_count[a] == n,
            AtomPrim::HasRingBond => p.ring_bond_count[a] > 0,
            AtomPrim::RingBondCount(n) => p.ring_bond_count[a] == n,
            AtomPrim::Recursive(id) => {
                if self.cache[id].is_empty() {
                    self.cache[id] = vec![0; self.mol.atoms.len()];
                }
                if self.cache[id][a] == 0 {
                    let pat = &self.smarts.recursive[id];
                    let found = self.embed(pat, Some(a), &mut |_| true);
                    self.cache[id][a] = if found { 2 } else { 1 };
                }
                self.cache[id][a] == 2
            }
        }
    }
}

struct Parser<'a> {
    s: &'a [u8],
    pos: usize,
    recursive: &'a mut Vec<Pattern>,
}

impl<'a> Parser<'a> {
    fn new(text: &'a str, recursive: &'a mut Vec<Pattern>) -> Parser<'a> {
        Parser {
            s: text.as_bytes(),
            pos: 0,
            recursive,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.s.get(self.pos).copied()
    }

    fn peek_at(&self, k: usize) -> Option<u8> {
        self.s.get(self.pos + k).copied()
    }

    fn err<T>(&self, msg: &str) -> Result<T, String> {
        Err(format!("{msg} at position {}", self.pos))
    }

    fn number(&mut self) -> Option<u32> {
        let start = self.pos;
        while self.peek().is_some_and(|c| c.is_ascii_digit()) {
            self.pos += 1;
        }
        if start == self.pos {
            None
        } else {
            std::str::from_utf8(&self.s[start..self.pos])
                .ok()?
                .parse()
                .ok()
        }
    }

    fn pattern(&mut self) -> Result<Pattern, String> {
        let mut pat = Pattern {
            atoms: Vec::new(),
            maps: Vec::new(),
            bonds: Vec::new(),
            back: Vec::new(),
        };
        let mut prev: Option<usize> = None;
        let mut branches: Vec<Option<usize>> = Vec::new();
        let mut pending: Option<Expr<BondPrim>> = None;
        let mut rings: Vec<(u32, usize, Option<Expr<BondPrim>>)> = Vec::new();
        while let Some(c) = self.peek() {
            match c {
                b'(' => {
                    if prev.is_none() || pending.is_some() {
                        return self.err("branch without a preceding atom");
                    }
                    branches.push(prev);
                    self.pos += 1;
                }
                b')' => {
                    if pending.is_some() {
                        return self.err("dangling bond");
                    }
                    prev = branches
                        .pop()
                        .ok_or_else(|| format!("unbalanced ')' at {}", self.pos))?;
                    self.pos += 1;
                }
                b'.' => {
                    if pending.is_some() {
                        return self.err("dangling bond");
                    }
                    prev = None;
                    self.pos += 1;
                }
                b'0'..=b'9' | b'%' => {
                    let Some(atom) = prev else {
                        return self.err("ring closure without an atom");
                    };
                    let label = if c == b'%' {
                        self.pos += 1;
                        let d: Vec<u8> = (0..2).filter_map(|k| self.peek_at(k)).collect();
                        if d.len() != 2 || !d.iter().all(u8::is_ascii_digit) {
                            return self.err("ring closure %nn needs two digits");
                        }
                        self.pos += 2;
                        u32::from(d[0] - b'0') * 10 + u32::from(d[1] - b'0')
                    } else {
                        self.pos += 1;
                        u32::from(c - b'0')
                    };
                    let bond = pending.take();
                    if let Some(k) = rings.iter().position(|r| r.0 == label) {
                        let (_, other, first) = rings.remove(k);
                        if other == atom {
                            return self.err("ring closure to the same atom");
                        }
                        let expr = match (first, bond) {
                            (Some(x), Some(y)) if x != y => {
                                return self.err("conflicting ring-closure bonds");
                            }
                            (Some(x), _) | (None, Some(x)) => x,
                            (None, None) => Expr::Prim(BondPrim::SingleOrAromatic),
                        };
                        add_bond(&mut pat, other, atom, expr)?;
                    } else {
                        rings.push((label, atom, bond));
                    }
                }
                b'-' | b'=' | b'#' | b':' | b'~' | b'@' | b'!' | b'/' | b'\\' | b'$' => {
                    if prev.is_none() || pending.is_some() {
                        return self.err("bond without a preceding atom");
                    }
                    pending = Some(self.bond_semi()?);
                }
                _ => {
                    let (expr, map) = self.atom()?;
                    pat.atoms.push(expr);
                    pat.maps.push(map);
                    pat.back.push(Vec::new());
                    let k = pat.atoms.len() - 1;
                    if let Some(p) = prev {
                        let bond = pending
                            .take()
                            .unwrap_or(Expr::Prim(BondPrim::SingleOrAromatic));
                        add_bond(&mut pat, p, k, bond)?;
                    } else if pending.is_some() {
                        return self.err("bond without a preceding atom");
                    }
                    prev = Some(k);
                }
            }
        }
        if pending.is_some() {
            return self.err("dangling bond");
        }
        if !branches.is_empty() {
            return self.err("unclosed branch");
        }
        if !rings.is_empty() {
            return self.err("unclosed ring");
        }
        if pat.atoms.is_empty() {
            return self.err("empty pattern");
        }
        Ok(pat)
    }

    fn atom(&mut self) -> Result<(Expr<AtomPrim>, u32), String> {
        let c = self.peek().unwrap();
        if c == b'[' {
            self.pos += 1;
            let expr = if let Some(h) = self.hydrogen_atom() {
                h
            } else {
                self.atom_semi()?
            };
            let mut map = 0;
            if self.peek() == Some(b':') {
                self.pos += 1;
                map = self.number().ok_or("atom map needs a number")?;
            }
            if self.peek() != Some(b']') {
                return self.err("expected ']'");
            }
            self.pos += 1;
            return Ok((expr, map));
        }
        let two = self.peek_at(1);
        let prim = match c {
            b'*' => AtomPrim::Any,
            b'a' => AtomPrim::Aromatic,
            b'A' => AtomPrim::Aliphatic,
            b'C' if two == Some(b'l') => {
                self.pos += 1;
                AtomPrim::Element(17, false)
            }
            b'B' if two == Some(b'r') => {
                self.pos += 1;
                AtomPrim::Element(35, false)
            }
            b'B' => AtomPrim::Element(5, false),
            b'C' => AtomPrim::Element(6, false),
            b'N' => AtomPrim::Element(7, false),
            b'O' => AtomPrim::Element(8, false),
            b'F' => AtomPrim::Element(9, false),
            b'P' => AtomPrim::Element(15, false),
            b'S' => AtomPrim::Element(16, false),
            b'I' => AtomPrim::Element(53, false),
            b'b' => AtomPrim::Element(5, true),
            b'c' => AtomPrim::Element(6, true),
            b'n' => AtomPrim::Element(7, true),
            b'o' => AtomPrim::Element(8, true),
            b'p' => AtomPrim::Element(15, true),
            b's' => AtomPrim::Element(16, true),
            _ => return self.err(&format!("unexpected character {:?}", c as char)),
        };
        self.pos += 1;
        Ok((Expr::Prim(prim), 0))
    }

    /// RDKit's `hydrogen_atom` rule: `[H]`, `[H+]`, `[H:1]` mean a hydrogen
    /// atom, not an H count.
    fn hydrogen_atom(&mut self) -> Option<Expr<AtomPrim>> {
        if self.peek() != Some(b'H') {
            return None;
        }
        let save = self.pos;
        self.pos += 1;
        let charge = self.charge_spec();
        if matches!(self.peek(), Some(b']') | Some(b':')) {
            let h = Expr::Prim(AtomPrim::AtomicNum(1));
            return Some(match charge {
                Some(q) => Expr::And(Box::new(h), Box::new(Expr::Prim(AtomPrim::Charge(q)))),
                None => h,
            });
        }
        self.pos = save;
        None
    }

    fn charge_spec(&mut self) -> Option<i8> {
        let sign: i8 = match self.peek() {
            Some(b'+') => 1,
            Some(b'-') => -1,
            _ => return None,
        };
        let sym = self.peek().unwrap();
        self.pos += 1;
        if self.peek() == Some(sym) {
            self.pos += 1;
            return Some(2 * sign);
        }
        Some(match self.number() {
            Some(n) => sign * n as i8,
            None => sign,
        })
    }

    fn atom_semi(&mut self) -> Result<Expr<AtomPrim>, String> {
        let mut e = self.atom_or()?;
        while self.peek() == Some(b';') {
            self.pos += 1;
            e = Expr::And(Box::new(e), Box::new(self.atom_or()?));
        }
        Ok(e)
    }

    fn atom_or(&mut self) -> Result<Expr<AtomPrim>, String> {
        let mut e = self.atom_and()?;
        while self.peek() == Some(b',') {
            self.pos += 1;
            e = Expr::Or(Box::new(e), Box::new(self.atom_and()?));
        }
        Ok(e)
    }

    fn atom_and(&mut self) -> Result<Expr<AtomPrim>, String> {
        let mut e = self.atom_not()?;
        loop {
            match self.peek() {
                Some(b'&') => self.pos += 1,
                Some(b';') | Some(b',') | Some(b']') | Some(b':') | None => break,
                _ => {}
            }
            e = Expr::And(Box::new(e), Box::new(self.atom_not()?));
        }
        Ok(e)
    }

    fn atom_not(&mut self) -> Result<Expr<AtomPrim>, String> {
        if self.peek() == Some(b'!') {
            self.pos += 1;
            return Ok(Expr::Not(Box::new(self.atom_not()?)));
        }
        Ok(Expr::Prim(self.atom_prim()?))
    }

    fn atom_prim(&mut self) -> Result<AtomPrim, String> {
        let Some(c) = self.peek() else {
            return self.err("unterminated atom");
        };
        let next = self.peek_at(1);
        // Optional count with a default when absent.
        macro_rules! count {
            ($default:expr) => {{
                self.pos += 1;
                self.number().unwrap_or($default)
            }};
        }
        Ok(match c {
            b'*' => {
                self.pos += 1;
                AtomPrim::Any
            }
            b'#' => {
                self.pos += 1;
                let z = self.number().ok_or("'#' needs an atomic number")?;
                AtomPrim::AtomicNum(u8::try_from(z).map_err(|_| "atomic number too large")?)
            }
            b'$' if next == Some(b'(') => {
                self.pos += 2;
                let start = self.pos;
                let mut depth = 1;
                while depth > 0 {
                    match self.peek() {
                        Some(b'(') => depth += 1,
                        Some(b')') => depth -= 1,
                        None => return self.err("unterminated recursive SMARTS"),
                        _ => {}
                    }
                    self.pos += 1;
                }
                let inner = std::str::from_utf8(&self.s[start..self.pos - 1]).unwrap();
                let pat = Parser::new(inner, self.recursive)
                    .pattern()
                    .map_err(|e| format!("in $({inner}): {e}"))?;
                self.recursive.push(pat);
                AtomPrim::Recursive(self.recursive.len() - 1)
            }
            b'+' | b'-' => AtomPrim::Charge(self.charge_spec().unwrap()),
            b'D' => AtomPrim::Degree(count!(1) as u8),
            b'X' => AtomPrim::TotalDegree(count!(1) as u8),
            b'H' => AtomPrim::HCount(count!(1) as u8),
            b'v' => AtomPrim::Valence(count!(1) as u8),
            b'R' => {
                self.pos += 1;
                self.number()
                    .map_or(AtomPrim::InRing, |n| AtomPrim::NumRings(n as u16))
            }
            b'r' => {
                self.pos += 1;
                self.number()
                    .map_or(AtomPrim::InRing, |n| AtomPrim::MinRingSize(n as u16))
            }
            b'x' => {
                self.pos += 1;
                self.number()
                    .map_or(AtomPrim::HasRingBond, |n| AtomPrim::RingBondCount(n as u8))
            }
            b'a' if !matches!(next, Some(b's')) => {
                self.pos += 1;
                AtomPrim::Aromatic
            }
            b'A' if !next.is_some_and(|n| n.is_ascii_lowercase()) => {
                self.pos += 1;
                AtomPrim::Aliphatic
            }
            b'@' => return self.err("chirality is not supported"),
            b'0'..=b'9' => return self.err("isotopes are not supported"),
            b'c' | b'n' | b'o' | b'p' | b's' | b'b' | b'a' | b't' => {
                // Aromatic symbols, two-letter first (se, as, te, si).
                let two = next.map(|n| [c.to_ascii_uppercase(), n]);
                for (sym, z) in [(*b"Se", 34u8), (*b"As", 33), (*b"Te", 52), (*b"Si", 14)] {
                    if two == Some(sym) {
                        self.pos += 2;
                        return Ok(AtomPrim::Element(z, true));
                    }
                }
                let z = match c {
                    b'c' => 6,
                    b'n' => 7,
                    b'o' => 8,
                    b'p' => 15,
                    b's' => 16,
                    b'b' => 5,
                    _ => return self.err("unknown aromatic symbol"),
                };
                self.pos += 1;
                AtomPrim::Element(z, true)
            }
            b'A'..=b'Z' => {
                if let Some(n) = next.filter(u8::is_ascii_lowercase) {
                    let sym = [c, n];
                    if let Some(z) = atomic_number(std::str::from_utf8(&sym).unwrap()) {
                        self.pos += 2;
                        return Ok(AtomPrim::Element(z, false));
                    }
                }
                let z = atomic_number(std::str::from_utf8(&[c]).unwrap())
                    .ok_or_else(|| format!("unknown element at position {}", self.pos))?;
                self.pos += 1;
                AtomPrim::Element(z, false)
            }
            _ => return self.err(&format!("unsupported atom primitive {:?}", c as char)),
        })
    }

    fn bond_semi(&mut self) -> Result<Expr<BondPrim>, String> {
        let mut e = self.bond_or()?;
        while self.peek() == Some(b';') {
            self.pos += 1;
            e = Expr::And(Box::new(e), Box::new(self.bond_or()?));
        }
        Ok(e)
    }

    fn bond_or(&mut self) -> Result<Expr<BondPrim>, String> {
        let mut e = self.bond_and()?;
        while self.peek() == Some(b',') {
            self.pos += 1;
            e = Expr::Or(Box::new(e), Box::new(self.bond_and()?));
        }
        Ok(e)
    }

    fn bond_and(&mut self) -> Result<Expr<BondPrim>, String> {
        let mut e = self.bond_not()?;
        loop {
            match self.peek() {
                Some(b'&') => self.pos += 1,
                Some(b'-' | b'=' | b'#' | b':' | b'~' | b'@' | b'!' | b'/' | b'\\' | b'$') => {}
                _ => break,
            }
            e = Expr::And(Box::new(e), Box::new(self.bond_not()?));
        }
        Ok(e)
    }

    fn bond_not(&mut self) -> Result<Expr<BondPrim>, String> {
        let Some(c) = self.peek() else {
            return self.err("dangling bond");
        };
        self.pos += 1;
        Ok(Expr::Prim(match c {
            b'!' => return Ok(Expr::Not(Box::new(self.bond_not()?))),
            b'-' => BondPrim::Single,
            b'=' => BondPrim::Double,
            b'#' => BondPrim::Triple,
            b':' => BondPrim::Aromatic,
            b'~' => BondPrim::Any,
            b'@' => BondPrim::Ring,
            b'/' | b'\\' => BondPrim::SingleOrAromatic,
            b'$' => return self.err("quadruple bonds are not supported"),
            _ => {
                self.pos -= 1;
                return self.err("expected a bond primitive");
            }
        }))
    }
}

fn add_bond(pat: &mut Pattern, i: usize, j: usize, expr: Expr<BondPrim>) -> Result<(), String> {
    let (lo, hi) = (i.min(j), i.max(j));
    if pat.back[hi].iter().any(|&(o, _)| o == lo) {
        return Err(format!("duplicate bond between query atoms {lo} and {hi}"));
    }
    pat.bonds.push((lo, hi, expr));
    pat.back[hi].push((lo, pat.bonds.len() - 1));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ff::sdf::read_sdf;

    fn sexpr(e: &Expr<AtomPrim>) -> String {
        match e {
            Expr::Prim(p) => format!("{p:?}"),
            Expr::Not(x) => format!("!{}", sexpr(x)),
            Expr::And(x, y) => format!("(& {} {})", sexpr(x), sexpr(y)),
            Expr::Or(x, y) => format!("(, {} {})", sexpr(x), sexpr(y)),
        }
    }

    fn first_atom(s: &str) -> String {
        sexpr(&Smarts::parse(s).unwrap().main.atoms[0])
    }

    #[test]
    fn operator_precedence() {
        // ! > implicit/& > , > ;
        assert_eq!(
            first_atom("[#6,#7X3;!H0]"),
            "(& (, AtomicNum(6) (& AtomicNum(7) TotalDegree(3))) !HCount(0))"
        );
        assert_eq!(
            first_atom("[#6&X4,#8]"),
            "(, (& AtomicNum(6) TotalDegree(4)) AtomicNum(8))"
        );
        assert_eq!(first_atom("[!#1!#6]"), "(& !AtomicNum(1) !AtomicNum(6))");
        assert_eq!(first_atom("[R]"), "InRing");
        assert_eq!(
            first_atom("[r5x2+0]"),
            "(& (& MinRingSize(5) RingBondCount(2)) Charge(0))"
        );
        assert_eq!(first_atom("[H]"), "AtomicNum(1)");
        assert_eq!(first_atom("[#6H2]"), "(& AtomicNum(6) HCount(2))");
        assert_eq!(first_atom("[Cl-]"), "(& Element(17, false) Charge(-1))");
        assert_eq!(first_atom("[c]"), "Element(6, true)");
    }

    #[test]
    fn maps_ring_closures_and_bonds() {
        let s = Smarts::parse("[#6X4:1]1-[#6:2]-[#6]~;!@[#8]-;@[#6:3]1").unwrap();
        assert_eq!(s.n_tagged(), 3);
        assert_eq!(s.main.atoms.len(), 5);
        assert_eq!(s.main.bonds.len(), 5);
        assert_eq!(s.main.bonds[4].0, 0, "ring closure bond to the first atom");
        let s = Smarts::parse("[*:3]~[*:1]-[*:2]").unwrap();
        assert_eq!(s.tagged, vec![1, 2, 0]);
    }

    #[test]
    fn parse_errors() {
        for bad in [
            "[#6",
            "[#6]1",
            "[#6](",
            "[#6])",
            "[#6]-",
            "[C@H]",
            "[13C]",
            "[#6:1][#6:1]",
            "",
            "[$([#6]]",
        ] {
            assert!(Smarts::parse(bad).is_err(), "{bad:?} should fail");
        }
    }

    const ETHANOL: &str = "ethanol
  test

  9  8  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0
    1.5000    0.0000    0.0000 C   0  0
    2.0000    1.4000    0.0000 O   0  0
    0.0000    0.0000    1.0000 H   0  0
    0.0000    1.0000    0.0000 H   0  0
    0.0000   -1.0000    0.0000 H   0  0
    1.5000    0.0000    1.0000 H   0  0
    1.5000    0.0000   -1.0000 H   0  0
    3.0000    1.4000    0.0000 H   0  0
  1  2  1  0
  2  3  1  0
  1  4  1  0
  1  5  1  0
  1  6  1  0
  2  7  1  0
  2  8  1  0
  3  9  1  0
M  END
$$$$
";

    #[test]
    fn hand_matches_on_ethanol() {
        let mol = &read_sdf(ETHANOL).unwrap()[0];
        let p = Perception::new(mol);
        let m = |s: &str| Smarts::parse(s).unwrap().tagged_matches(mol, &p);
        assert_eq!(m("[#6X4:1]-[#8X2H1:2]"), vec![vec![1, 2]]);
        // All embeddings: both orders of a symmetric pattern.
        assert_eq!(m("[#6:1]~[#6:2]").len(), 2);
        assert_eq!(m("[#1:1]-[#6X4:2]").len(), 5);
        // Untagged atoms do not multiply the tuples.
        assert_eq!(m("[#8:1]-[#6]-[#1]"), vec![vec![2]]);
        // Recursive: carbon bonded to oxygen.
        assert_eq!(m("[$([#6]-[#8]):1]"), vec![vec![1]]);
        assert_eq!(m("[!$([#6]-[#8]);#6:1]"), vec![vec![0]]);
        assert!(m("[#6:1]=[#6:2]").is_empty());
        assert!(m("[#6R:1]").is_empty());
        assert_eq!(m("[#6:1]-[#6:2]-[#8:3]-[#1:4]"), vec![vec![0, 1, 2, 8]]);
    }
}
