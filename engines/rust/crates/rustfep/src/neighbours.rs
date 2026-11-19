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

/// Bits of an atom entry that hold the atom index.
pub const ATOM_MASK: u32 = (1 << 30) - 1;

#[derive(Debug, Clone, Default)]
pub struct NeighbourTable {
    /// Per atom: segment A is `entries[o[0]..o[1]]`, segment B
    /// `entries[o[2]..o[3]]`.
    pub offsets: Vec<[u32; 4]>,
    pub entries: Vec<u32>,
    /// Numbers of atom entries and of water entries.
    pub sizes: (usize, usize),
    /// Scratch: per atom the next free slot of each segment.
    cursor: Vec<[u32; 2]>,
}

impl NeighbourTable {
    /// Rebuilds the table from Q's lists: `pairs` (solute–solute), `pw`
    /// (solute atom, water atom) and `ww` (`nbwwlist`: per water its
    /// partner waters' first atoms, each list ended by `None`).
    pub fn build(
        &mut self,
        natom: usize,
        nat_solute: usize,
        pairs: &[Pair],
        pw: &[Pair],
        ww: &[Option<usize>],
    ) {
        assert!(natom <= ATOM_MASK as usize, "too many atoms for the table");
        let ns = nat_solute;
        // Entries per segment (a water's segment B: counted at its first atom).
        let count = &mut self.cursor;
        count.clear();
        count.resize(natom, [0u32; 2]);
        for p in pairs {
            count[p.i()][0] += 1;
            count[p.j()][0] += 1;
        }
        for p in pw {
            count[p.i()][1] += 1;
            count[p.j()][0] += 1;
        }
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
        let cursor = count;
        self.entries.clear();
        self.entries.resize(total, 0);
        let entries = &mut self.entries;
        let mut put = |atom: usize, segment: usize, value: u32| {
            let slot = &mut cursor[atom][segment];
            entries[*slot as usize] = value;
            *slot += 1;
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
        self.sizes = (2 * (pairs.len() + pw.len()), 2 * water_pairs);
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
}
