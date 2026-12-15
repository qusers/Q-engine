//! Per-atom neighbour table of the sphere pair lists (`nbpp`, `nbpw`,
//! `nbww`): every pair stored under both of its atoms, so that a kernel
//! can sum one atom's terms without touching another atom's result. The
//! Metal path (`docs/metal.md`) evaluates it on the GPU; this module is
//! plain Rust and is built and tested on every platform.
//!
//! Per atom there are two segments of [`NeighbourTable::entries`]:
//! - **A**, solute partners: `atom | (LJ code − 1) << 30` (solute–solute
//!   pairs of a solute atom; solute–water pairs of a water atom);
//! - **B**, water partners. For a solute atom the same format (the water
//!   atoms of its solute–water pairs). For a water atom the first atoms of
//!   the partner molecules of `nbwwlist` (all nine atom pairs are meant);
//!   the three atoms of a water share one segment.
//!
//! Entries keep the order of Q's lists.

use crate::nonbonded::Pair;
use rayon::prelude::*;

/// The type of "no caller storage" for [`NeighbourTable::build_with`].
type OwnStorage<'a> = fn(usize) -> &'a mut [u32];

/// Bits of an atom entry that hold the atom index.
pub const ATOM_MASK: u32 = (1 << 30) - 1;

#[derive(Debug, Clone, Default)]
pub struct NeighbourTable {
    // Private, so that a table can only come from `build`, which checks
    // every index: the GPU kernel reads it without bounds checks.
    offsets: Vec<[u32; 4]>,
    entries: Vec<u32>,
    sizes: (usize, usize),
    natom: usize,
    nat_solute: usize,
    /// Scratch: per atom the next free slot of each segment.
    cursor: Vec<[u32; 2]>,
}

impl NeighbourTable {
    /// Per atom `o`: segment A is `entries()[o[0]..o[1]]`, segment B
    /// `entries()[o[2]..o[3]]`.
    pub fn offsets(&self) -> &[[u32; 4]] {
        &self.offsets
    }

    /// The entries of all segments. Every atom entry names an atom below
    /// [`Self::natom`]; every water entry is the first atom of a water
    /// whose three atoms are below it. Empty after [`Self::build_into`],
    /// which writes them to the caller's storage.
    pub fn entries(&self) -> &[u32] {
        &self.entries
    }

    /// Numbers of atom entries and of water entries.
    pub fn sizes(&self) -> (usize, usize) {
        self.sizes
    }

    /// Atoms, and solute atoms, of the system the table was built for.
    pub fn natom(&self) -> usize {
        self.natom
    }

    pub fn nat_solute(&self) -> usize {
        self.nat_solute
    }

    /// Rebuilds the table from Q's lists: `pairs` (solute–solute), `pw`
    /// (solute atom, water atom) and `ww` (`nbwwlist`: per water its
    /// partner waters' first atoms, each list ended by `None`). Runs on
    /// the thread pool; the table does not depend on the thread count.
    pub fn build(
        &mut self,
        natom: usize,
        nat_solute: usize,
        pairs: &[Pair],
        pw: &[Pair],
        ww: &[Option<usize>],
    ) {
        let tasks = crate::par::threads();
        self.build_with(tasks, natom, nat_solute, pairs, pw, ww, None::<OwnStorage>);
    }

    /// [`Self::build`] with the entries written to `storage(len)`, which
    /// must return a slice of `len` elements (the Metal path hands out its
    /// buffer shared with the GPU, so the entries are not copied). Every
    /// element is written. The offsets stay in the table.
    pub fn build_into<'a>(
        &mut self,
        natom: usize,
        nat_solute: usize,
        pairs: &[Pair],
        pw: &[Pair],
        ww: &[Option<usize>],
        storage: impl FnOnce(usize) -> &'a mut [u32],
    ) {
        let (tasks, storage) = (crate::par::threads(), Some(storage));
        self.build_with(tasks, natom, nat_solute, pairs, pw, ww, storage);
    }

    /// The invariants the GPU kernel reads the table under: solute–solute
    /// pairs join two solute atoms, solute–water pairs a solute atom (`i`)
    /// and a water atom (`j`), every LJ code is 1, 2 or 3 (two bits of an
    /// entry), and every `nbwwlist` entry and owner is the first atom of a
    /// complete water. The kernel's segment layout depends on these roles
    /// (a water atom's segment B holds molecules, a solute atom's atoms).
    pub fn validate(
        natom: usize,
        nat_solute: usize,
        pairs: &[Pair],
        pw: &[Pair],
        ww: &[Option<usize>],
    ) -> Result<(), String> {
        let ns = nat_solute;
        if natom > ATOM_MASK as usize {
            return Err(format!("{natom} atoms exceed the table's index range"));
        }
        if ns > natom || !(natom - ns).is_multiple_of(3) {
            return Err(format!(
                "{natom} atoms with {ns} solute atoms is not whole waters"
            ));
        }
        let code = |p: &Pair| (1..=3).contains(&p.ljcod);
        let pp_ok = |p: &Pair| p.i() < ns && p.j() < ns && code(p);
        let pw_ok = |p: &Pair| p.i() < ns && p.j() >= ns && p.j() < natom && code(p);
        // The two long lists on the thread pool; the first offender is
        // looked up in order only when there is one.
        let fine = if crate::par::threads() > 1 {
            pairs.par_iter().all(pp_ok) && pw.par_iter().all(pw_ok)
        } else {
            pairs.iter().all(pp_ok) && pw.iter().all(pw_ok)
        };
        if fine {
            // Neither `find` below can succeed.
        } else if let Some(p) = pairs.iter().find(|p| !pp_ok(p)) {
            return Err(format!(
                "solute-solute pair ({}, {}) with LJ code {} is not two solute atoms with code 1-3",
                p.i(),
                p.j(),
                p.ljcod
            ));
        } else if let Some(p) = pw.iter().find(|p| !pw_ok(p)) {
            return Err(format!(
                "solute-water pair ({}, {}) with LJ code {} is not (solute atom, water atom) with code 1-3",
                p.i(),
                p.j(),
                p.ljcod
            ));
        }
        let nwat = (natom - ns) / 3;
        let mut iw = 0;
        for e in ww {
            match e {
                Some(o) => {
                    if iw >= nwat {
                        return Err(format!("nbwwlist has entries for more than {nwat} waters"));
                    }
                    if !(*o >= ns && (*o - ns).is_multiple_of(3) && *o + 3 <= natom) {
                        return Err(format!(
                            "nbwwlist entry {o} is not the first atom of a water"
                        ));
                    }
                }
                None => iw += 1,
            }
        }
        Ok(())
    }

    /// [`Self::build`] in `tasks` pieces: the counts per piece of each
    /// list, the fill per range of destination atoms (each range owns a
    /// contiguous part of `entries`, and scans the lists in order, so
    /// every segment is in list order whatever `tasks` is).
    #[allow(clippy::too_many_arguments)]
    fn build_with<'a>(
        &mut self,
        tasks: usize,
        natom: usize,
        nat_solute: usize,
        pairs: &[Pair],
        pw: &[Pair],
        ww: &[Option<usize>],
        storage: Option<impl FnOnce(usize) -> &'a mut [u32]>,
    ) {
        // Every invariant the GPU kernel relies on is checked here, before
        // the table changes: a failed (panicking) build leaves the previous
        // table as it was.
        if let Err(e) = Self::validate(natom, nat_solute, pairs, pw, ww) {
            panic!("neighbour table: {e}");
        }
        (self.natom, self.nat_solute) = (natom, nat_solute);
        let ns = nat_solute;
        let tasks = tasks.max(1);
        // Entries per segment (a water's segment B: counted at its first atom).
        let count_pp = |part: &[Pair], count: &mut [[u32; 2]]| {
            for p in part {
                count[p.i()][0] += 1;
                count[p.j()][0] += 1;
            }
        };
        let count_pw = |part: &[Pair], count: &mut [[u32; 2]]| {
            for p in part {
                count[p.i()][1] += 1;
                count[p.j()][0] += 1;
            }
        };
        let count = &mut self.cursor;
        count.clear();
        count.resize(natom, [0u32; 2]);
        if tasks == 1 {
            count_pp(pairs, count);
            count_pw(pw, count);
        } else {
            let piece = |len: usize| len.div_ceil(tasks).max(1);
            let counted = |f: &(dyn Fn(&mut [[u32; 2]]) + Sync)| {
                let mut c = vec![[0u32; 2]; natom];
                f(&mut c);
                c
            };
            let parts = (pairs.par_chunks(piece(pairs.len())))
                .map(|part| counted(&|c| count_pp(part, c)))
                .chain(
                    pw.par_chunks(piece(pw.len()))
                        .map(|part| counted(&|c| count_pw(part, c))),
                )
                .collect::<Vec<_>>();
            for part in &parts {
                for (c, p) in count.iter_mut().zip(part) {
                    c[0] += p[0];
                    c[1] += p[1];
                }
            }
        }
        // Indices, roles and codes were checked by `validate`.
        let (mut iw, mut water_pairs) = (0, 0);
        for e in ww {
            match e {
                Some(o) => {
                    count[ns + 3 * iw][1] += 1;
                    count[*o][1] += 1;
                    water_pairs += 1;
                }
                None => iw += 1,
            }
        }
        let total = 2 * (pairs.len() + pw.len() + water_pairs);
        assert!(total < u32::MAX as usize, "neighbour table too large");
        // Segment bounds; `cursor` then holds the next free slot of each.
        self.offsets.clear();
        self.offsets.reserve(natom);
        let mut next = 0u32;
        for i in 0..natom {
            let [na, nb] = count[i];
            let a0 = next;
            next += na;
            // A solute atom, or the first atom of a water, starts a segment
            // B; a water's other atoms share it.
            let (b0, b1) = if i < ns || (i - ns).is_multiple_of(3) {
                let b0 = next;
                next += nb;
                (b0, next)
            } else {
                let first = self.offsets[i - (i - ns) % 3];
                (first[2], first[3])
            };
            self.offsets.push([a0, a0 + na, b0, b1]);
            count[i] = [a0, b0];
        }
        debug_assert_eq!(next as usize, total);
        self.entries.clear();
        let all_entries: &mut [u32] = match storage {
            Some(storage) => {
                let s = storage(total);
                assert_eq!(s.len(), total, "neighbour table: storage of the wrong size");
                s
            }
            None => {
                self.entries.resize(total, 0);
                &mut self.entries
            }
        };
        self.sizes = (2 * (pairs.len() + pw.len()), 2 * water_pairs);
        // Ranges of destination atoms with about equal numbers of entries.
        // The entries of atoms `lo..hi` are `entries[start(lo)..start(hi)]`
        // (segments are laid out in atom order; a shared water segment
        // lies with the water's first atom, which is also its key below).
        let offsets = &self.offsets;
        let start = |atom: usize| offsets.get(atom).map_or(total, |o| o[0] as usize);
        let mut bounds = vec![0usize];
        for k in 1..tasks {
            let target = k * total / tasks;
            let atom = offsets.partition_point(|o| (o[0] as usize) < target);
            bounds.push(atom.max(*bounds.last().unwrap()));
        }
        bounds.push(natom);
        let mut ranges = Vec::with_capacity(tasks);
        let (mut entries, mut cursor) = (all_entries, &mut self.cursor[..]);
        for k in 0..tasks {
            let (lo, hi) = (bounds[k], bounds[k + 1]);
            let (e, rest) = entries.split_at_mut(start(hi) - start(lo));
            let (c, more) = cursor.split_at_mut(hi - lo);
            (entries, cursor) = (rest, more);
            ranges.push((lo, hi, start(lo) as u32, e, c));
        }
        type Range<'a> = (usize, usize, u32, &'a mut [u32], &'a mut [[u32; 2]]);
        let fill = |(lo, hi, base, entries, cursor): Range| {
            let mut put = |atom: usize, segment: usize, value: u32| {
                if atom >= lo && atom < hi {
                    let slot = &mut cursor[atom - lo][segment];
                    entries[(*slot - base) as usize] = value;
                    *slot += 1;
                }
            };
            let tag = |atom: usize, code: u8| atom as u32 | (u32::from(code - 1) << 30);
            for p in pairs {
                put(p.i(), 0, tag(p.j(), p.ljcod));
                put(p.j(), 0, tag(p.i(), p.ljcod));
            }
            for p in pw {
                put(p.i(), 1, tag(p.j(), p.ljcod));
                put(p.j(), 0, tag(p.i(), p.ljcod));
            }
            let mut iw = 0;
            for e in ww {
                match e {
                    Some(o) => {
                        put(ns + 3 * iw, 1, *o as u32);
                        put(*o, 1, (ns + 3 * iw) as u32);
                    }
                    None => iw += 1,
                }
            }
        };
        if tasks == 1 {
            ranges.into_iter().for_each(fill);
        } else {
            ranges.into_par_iter().for_each(fill);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two solute atoms and two waters (atoms 2–4 and 5–7).
    #[test]
    fn every_pair_is_listed_under_both_atoms_in_list_order() {
        let pairs = [Pair::new(0, 1, 3, 0)];
        let pw = [
            Pair::new(0, 2, 1, 0),
            Pair::new(0, 3, 1, 0),
            Pair::new(1, 5, 2, 0),
            Pair::new(0, 5, 1, 0),
        ];
        // Water 0 lists water 1 (first atom 5); water 1 lists nothing.
        let ww = [Some(5), None, None];
        let mut t = NeighbourTable::default();
        t.build(8, 2, &pairs, &pw, &ww);
        let code = |c: u32| (c - 1) << 30;
        let seg = |i: usize, b: bool| {
            let o = t.offsets[i];
            let (lo, hi) = if b { (o[2], o[3]) } else { (o[0], o[1]) };
            t.entries[lo as usize..hi as usize].to_vec()
        };
        assert_eq!(seg(0, false), [1 | code(3)]);
        assert_eq!(seg(0, true), [2 | code(1), 3 | code(1), 5 | code(1)]);
        assert_eq!(seg(1, false), [code(3)]);
        assert_eq!(seg(1, true), [5 | code(2)]);
        assert_eq!(seg(2, false), [code(1)]);
        assert_eq!(seg(3, false), [code(1)]);
        assert_eq!(seg(4, false), []);
        assert_eq!(seg(5, false), [1 | code(2), code(1)]);
        // A water's three atoms share the partner molecules.
        for a in 2..5 {
            assert_eq!(seg(a, true), [5]);
        }
        for a in 5..8 {
            assert_eq!(seg(a, true), [2]);
        }
        assert_eq!(t.sizes, (10, 2));
        assert_eq!(t.entries.len(), 12);
        // Rebuilding with other lists reuses the storage.
        t.build(8, 2, &[], &[], &[None, None]);
        assert!(t.entries.is_empty() && t.offsets.iter().all(|o| o == &[0; 4]));
    }

    /// Lists that break the kernel's role invariants are refused before
    /// the table changes (review of the metal branch, finding 1).
    #[test]
    fn malformed_lists_are_refused_and_the_old_table_is_kept() {
        let (natom, ns) = (8, 2);
        let ok_pw = [Pair::new(0, 2, 1, 0)];
        type Case = (&'static str, Vec<Pair>, Vec<Pair>, Vec<Option<usize>>);
        let bad: [Case; 7] = [
            (
                "pp with a water atom",
                vec![Pair::new(0, 2, 1, 0)],
                vec![],
                vec![None, None],
            ),
            (
                "pp code 0",
                vec![Pair::new(0, 1, 0, 0)],
                vec![],
                vec![None, None],
            ),
            (
                "pp code 4",
                vec![Pair::new(0, 1, 4, 0)],
                vec![],
                vec![None, None],
            ),
            (
                "pw with a solute j",
                vec![],
                vec![Pair::new(0, 1, 1, 0)],
                vec![None, None],
            ),
            (
                "pw with a water i",
                vec![],
                vec![Pair::new(5, 2, 1, 0)],
                vec![None, None],
            ),
            (
                "ww entry not a first atom",
                vec![],
                vec![],
                vec![Some(6), None, None],
            ),
            (
                "ww owner beyond the waters",
                vec![],
                vec![],
                vec![None, None, Some(5)],
            ),
        ];
        let mut t = NeighbourTable::default();
        t.build(natom, ns, &[], &ok_pw, &[None, None]);
        let before = (t.offsets.clone(), t.entries.clone(), t.sizes);
        for (what, pp, pw, ww) in bad {
            assert!(
                NeighbourTable::validate(natom, ns, &pp, &pw, &ww).is_err(),
                "{what} accepted"
            );
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                t.build(natom, ns, &pp, &pw, &ww)
            }));
            assert!(r.is_err(), "{what} built");
            assert_eq!(
                (t.offsets.clone(), t.entries.clone(), t.sizes),
                before,
                "{what}"
            );
        }
        assert!(NeighbourTable::validate(natom, ns, &[], &ok_pw, &[None, None]).is_ok());
    }

    /// The table is the same in any number of pieces (pseudo-random lists
    /// of 40 solute atoms and 20 waters).
    #[test]
    fn the_table_does_not_depend_on_the_number_of_tasks() {
        let (ns, nwat) = (40usize, 20usize);
        let natom = ns + 3 * nwat;
        let mut s = 0x2545_F491_4F6C_DD1Du64;
        let mut next = |n: usize| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % n as u64) as usize
        };
        let pairs: Vec<Pair> = (0..700)
            .map(|_| Pair::new(next(ns), next(ns), 1 + next(3) as u8, 0))
            .collect();
        let pw: Vec<Pair> = (0..500)
            .map(|_| Pair::new(next(ns), ns + next(3 * nwat), 1 + next(2) as u8, 0))
            .collect();
        let mut ww = Vec::new();
        for _ in 0..nwat {
            for _ in 0..next(6) {
                ww.push(Some(ns + 3 * next(nwat)));
            }
            ww.push(None);
        }
        let mut one = NeighbourTable::default();
        one.build_with(1, natom, ns, &pairs, &pw, &ww, None::<OwnStorage>);
        assert_eq!(one.entries.len(), one.sizes.0 + one.sizes.1);
        // Every atom entry appears under its partner as well.
        let mut directed = 0;
        for i in 0..natom {
            let o = one.offsets[i];
            let hi = if i < ns { o[3] } else { o[1] };
            for &e in &one.entries[o[0] as usize..hi as usize] {
                let j = (e & ATOM_MASK) as usize;
                let oj = one.offsets[j];
                let (lo, hi) = if i < ns && j < ns {
                    (oj[0], oj[1])
                } else if j < ns {
                    (oj[2], oj[3])
                } else {
                    (oj[0], oj[1])
                };
                let back = i as u32 | (e & !ATOM_MASK);
                assert!(one.entries[lo as usize..hi as usize].contains(&back));
                directed += 1;
            }
        }
        assert_eq!(directed, one.sizes.0);
        for tasks in [2, 3, 4, 7, 64, 1000] {
            let mut many = NeighbourTable::default();
            many.build_with(tasks, natom, ns, &pairs, &pw, &ww, None::<OwnStorage>);
            assert_eq!(many.offsets, one.offsets, "{tasks} tasks");
            assert_eq!(many.entries, one.entries, "{tasks} tasks");
            assert_eq!(many.sizes, one.sizes);
        }
        // The caller's storage receives the same entries.
        let mut external = vec![u32::MAX; one.entries.len() + 5];
        let mut into = NeighbourTable::default();
        into.build_into(natom, ns, &pairs, &pw, &ww, |n| &mut external[..n]);
        assert_eq!(into.offsets, one.offsets);
        assert!(into.entries.is_empty());
        assert_eq!(into.sizes, one.sizes);
        assert_eq!(external[..one.entries.len()], one.entries[..]);
        assert_eq!(external[one.entries.len()..], [u32::MAX; 5]);
    }
}
