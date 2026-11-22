//! Chemistry perceived from a Kekulé [`Molecule`] with explicit hydrogens:
//! neighbour lists, degrees, H counts, the ring set and MDL aromaticity,
//! as the OpenFF toolkit sees them through RDKit.
//!
//! OpenFF prepares a molecule for SMARTS matching with
//! `Chem.SanitizeMol(SANITIZE_ALL ^ ADJUSTHS ^ SETAROMATICITY)` followed by
//! `Chem.SetAromaticity(mol, AROMATICITY_MDL)` (`openff-toolkit` 0.19.0,
//! `RDKitToolkitWrapper._connection_table_to_rdkit`). Sanitisation stores
//! RDKit's *symmetrized SSSR*; SMARTS `r<n>`, `R<n>`, `x<n>`, `@` and the
//! aromaticity model all read that ring set. This module ports the
//! algorithms of RDKit `Release_2025_09_6` (`Code/GraphMol/FindRings.cpp`:
//! `findSSSR`, `symmetrizeSSSR`; `Code/GraphMol/Aromaticity.cpp`:
//! `mdlAromaticityHelper` and its callees) step by step, including their
//! traversal orders, so that the ring set of fused and bridged systems is
//! the one RDKit reports. RDKit is BSD-licensed.

use std::collections::{BTreeMap, HashSet, VecDeque};

use super::chem::Molecule;

/// Derived chemistry of one molecule.
#[derive(Debug, Clone)]
pub struct Perception {
    /// `(neighbour atom, bond index)` per atom, in bond order (RDKit's order).
    pub neighbors: Vec<Vec<(usize, usize)>>,
    /// Total degree (SMARTS `X`); hydrogens are explicit atoms.
    pub degree: Vec<u8>,
    /// Number of hydrogen neighbours (SMARTS `H`).
    pub h_count: Vec<u8>,
    /// Sum of bond orders (Kekulé).
    pub valence: Vec<u8>,
    /// RDKit's symmetrized SSSR, each ring as an atom path.
    pub rings: Vec<Vec<usize>>,
    /// The same rings as bond indices.
    pub bond_rings: Vec<Vec<usize>>,
    /// Number of rings containing each atom (SMARTS `R<n>`).
    pub atom_ring_count: Vec<u16>,
    /// Number of rings containing each bond.
    pub bond_ring_count: Vec<u16>,
    /// Size of the smallest ring containing each atom, 0 if none (`r<n>`).
    pub min_ring_size: Vec<u16>,
    /// Number of incident ring bonds (SMARTS `x<n>`).
    pub ring_bond_count: Vec<u8>,
    /// MDL aromaticity of atoms (SMARTS `a`/`A`).
    pub aromatic_atom: Vec<bool>,
    /// MDL aromaticity of bonds (bond type AROMATIC, SMARTS `:`).
    pub aromatic_bond: Vec<bool>,
}

impl Perception {
    pub fn new(mol: &Molecule) -> Perception {
        let n = mol.atoms.len();
        let mut neighbors = vec![Vec::new(); n];
        let mut valence = vec![0u8; n];
        for (k, b) in mol.bonds.iter().enumerate() {
            neighbors[b.i].push((b.j, k));
            neighbors[b.j].push((b.i, k));
            valence[b.i] += b.order;
            valence[b.j] += b.order;
        }
        let degree: Vec<u8> = neighbors.iter().map(|v| v.len() as u8).collect();
        let h_count = neighbors
            .iter()
            .map(|v| v.iter().filter(|(a, _)| mol.atoms[*a].element == 1).count() as u8)
            .collect();
        let graph = Graph {
            neighbors: &neighbors,
            bonds: mol.bonds.iter().map(|b| (b.i, b.j)).collect(),
        };
        let rings = graph.symmetrized_sssr();
        let bond_rings: Vec<Vec<usize>> = rings.iter().map(|r| graph.ring_bonds(r)).collect();
        let mut atom_ring_count = vec![0u16; n];
        let mut min_ring_size = vec![0u16; n];
        let mut bond_ring_count = vec![0u16; mol.bonds.len()];
        for (ring, bring) in rings.iter().zip(&bond_rings) {
            for &a in ring {
                atom_ring_count[a] += 1;
                let size = ring.len() as u16;
                if min_ring_size[a] == 0 || size < min_ring_size[a] {
                    min_ring_size[a] = size;
                }
            }
            for &b in bring {
                bond_ring_count[b] += 1;
            }
        }
        let ring_bond_count = neighbors
            .iter()
            .map(|v| v.iter().filter(|(_, b)| bond_ring_count[*b] > 0).count() as u8)
            .collect();
        let mut p = Perception {
            neighbors,
            degree,
            h_count,
            valence,
            rings,
            bond_rings,
            atom_ring_count,
            bond_ring_count,
            min_ring_size,
            ring_bond_count,
            aromatic_atom: vec![false; n],
            aromatic_bond: vec![false; mol.bonds.len()],
        };
        p.mdl_aromaticity(mol);
        p
    }

    /// Bond index between two atoms, if bonded.
    pub fn bond_between(&self, i: usize, j: usize) -> Option<usize> {
        self.neighbors[i]
            .iter()
            .find(|(a, _)| *a == j)
            .map(|(_, b)| *b)
    }

    /// RDKit `mdlAromaticityHelper` (MDL model: only C and N, only
    /// one-electron donors, no exocyclic multiple bonds, fused systems of up
    /// to six rings, Hückel 4n+2 with at least six atoms).
    fn mdl_aromaticity(&mut self, mol: &Molecule) {
        let candidate: Vec<bool> = (0..mol.atoms.len())
            .map(|a| self.mdl_candidate(mol, a))
            .collect();
        let c_rings: Vec<usize> = (0..self.rings.len())
            .filter(|&r| self.rings[r].iter().all(|&a| candidate[a]))
            .collect();
        let brings: Vec<Vec<usize>> = c_rings
            .iter()
            .map(|&r| self.bond_rings[r].clone())
            .collect();
        let srings: Vec<Vec<usize>> = c_rings.iter().map(|&r| self.rings[r].clone()).collect();
        let nr = c_rings.len();
        // makeRingNeighborMap(brings, maxSize = 24, maxOverlapSize = 1).
        let mut neigh: Vec<Vec<usize>> = vec![Vec::new(); nr];
        for i in 0..nr {
            if brings[i].len() > 24 {
                continue;
            }
            for j in i + 1..nr {
                if brings[j].len() > 24 {
                    continue;
                }
                let shared = brings[i].iter().filter(|b| brings[j].contains(b)).count();
                if shared == 1 {
                    neigh[i].push(j);
                    neigh[j].push(i);
                }
            }
        }
        let mut fus_done = vec![false; nr];
        let mut curr = 0;
        while curr < nr {
            let mut fused = Vec::new();
            pick_fused(curr, &neigh, &mut fused, &mut fus_done);
            self.huckel_fused(&srings, &brings, &fused, &neigh, mol);
            match (0..nr).find(|&r| !fus_done[r]) {
                Some(r) => curr = r,
                None => break,
            }
        }
    }

    /// `applyHuckelToFused` with the MDL settings (max 6 fused rings,
    /// minimum ring-system size 6, every candidate a one-electron donor).
    fn huckel_fused(
        &mut self,
        srings: &[Vec<usize>],
        brings: &[Vec<usize>],
        fused: &[usize],
        neigh: &[Vec<usize>],
        mol: &Molecule,
    ) {
        let nrings = fused.len();
        let ring_bonds: HashSet<usize> = fused
            .iter()
            .flat_map(|&r| brings[r].iter().copied())
            .collect();
        let mut done_bonds: HashSet<usize> = HashSet::new();
        for size in 1..=nrings.min(6) {
            if done_bonds.len() >= ring_bonds.len() {
                break;
            }
            let mut comb: Vec<usize> = (0..size).collect();
            loop {
                let cur: Vec<usize> = comb.iter().map(|&i| fused[i]).collect();
                if check_fused(&cur, neigh) {
                    let mut count = vec![0u8; mol.atoms.len()];
                    for &r in &cur {
                        for &a in &srings[r] {
                            count[a] += 1;
                        }
                    }
                    let unon = count.iter().filter(|&&c| c == 1 || c == 2).count();
                    if unon >= 6 && (unon - 2) % 4 == 0 {
                        let mut bond_count: BTreeMap<usize, u8> = BTreeMap::new();
                        for &r in &cur {
                            for &b in &brings[r] {
                                *bond_count.entry(b).or_default() += 1;
                            }
                        }
                        for (&b, &c) in &bond_count {
                            if c == 1 {
                                self.aromatic_bond[b] = true;
                                let bond = mol.bonds[b];
                                self.aromatic_atom[bond.i] = true;
                                self.aromatic_atom[bond.j] = true;
                                done_bonds.insert(b);
                            }
                        }
                    }
                }
                if !next_combination(&mut comb, nrings) {
                    break;
                }
            }
        }
    }

    /// MDL candidate atom: carbon or nitrogen, a one-electron donor
    /// (`getAtomDonorTypeArom(at, exocyclicBondsStealElectrons = false)`)
    /// and `isAtomCandForArom(at, edon, allowThirdRow = false,
    /// allowTripleBonds = false, allowHigherExceptions = false,
    /// onlyCorN = true, allowExocyclicMultipleBonds = false)`.
    fn mdl_candidate(&self, mol: &Molecule, a: usize) -> bool {
        let atom = &mol.atoms[a];
        let (default_valence, outer) = match atom.element {
            6 => (4i32, 4i32),
            7 => (3, 5),
            _ => return false,
        };
        if self.atom_ring_count[a] == 0 {
            return false;
        }
        let q = atom.formal_charge as i32;
        let degree = self.degree[a] as i32;
        let valence = self.valence[a] as i32;
        let nbrs = &self.neighbors[a];
        let order = |b: usize| mol.bonds[b].order;
        let in_ring = |b: usize| self.bond_ring_count[b] > 0;
        let noncyclic_multiple = nbrs.iter().any(|&(_, b)| !in_ring(b) && order(b) >= 2);
        let cyclic_multiple = nbrs.iter().any(|&(_, b)| in_ring(b) && order(b) >= 2);
        let unsaturations = valence - degree;

        // countAtomElec (no radicals: inputs have explicit H and full valence).
        let nelec = if degree > 3 {
            -1
        } else {
            let nlp = (outer - default_valence - q).max(0);
            let mut res = (default_valence - degree) + nlp;
            if res > 1 && unsaturations > 1 {
                res = 1;
            }
            res
        };
        let one_electron = match nelec {
            e if e < 0 => false,
            0 => !noncyclic_multiple && cyclic_multiple,
            1 => noncyclic_multiple || valence != degree,
            e => e % 2 == 1,
        };
        if !one_electron {
            return false;
        }

        // isAtomCandForArom: default valence of the isoelectronic element.
        let iso_valence = match atom.element as i32 - q {
            3 => 1,
            4 => 2,
            5 => 3,
            6 => 4,
            7 => 3,
            8 => 2,
            9 => 1,
            10 => 0,
            _ => i32::MAX,
        };
        if valence > iso_valence {
            return false;
        }
        if unsaturations > 1 {
            let mut n_mult = 0;
            for &(_, b) in nbrs {
                match order(b) {
                    2 => n_mult += 1,
                    3 => return false,
                    _ => {}
                }
            }
            if n_mult > 1 {
                return false;
            }
        }
        !noncyclic_multiple
    }

    /// Bond indices of an atom-path ring (RDKit `convertToBonds`).
    pub fn ring_bonds(&self, ring: &[usize]) -> Vec<usize> {
        (0..ring.len())
            .map(|k| {
                self.bond_between(ring[k], ring[(k + 1) % ring.len()])
                    .expect("ring atoms are bonded")
            })
            .collect()
    }
}

fn pick_fused(curr: usize, neigh: &[Vec<usize>], res: &mut Vec<usize>, done: &mut [bool]) {
    done[curr] = true;
    res.push(curr);
    for &n in &neigh[curr] {
        if !done[n] {
            pick_fused(n, neigh, res, done);
        }
    }
}

/// RDKit `checkFused`: the rings `rids` form one connected fused system.
fn check_fused(rids: &[usize], neigh: &[Vec<usize>]) -> bool {
    let mut done: Vec<bool> = (0..neigh.len()).map(|r| !rids.contains(&r)).collect();
    let mut fused = Vec::new();
    pick_fused(rids[0], neigh, &mut fused, &mut done);
    fused.len() == rids.len()
}

/// Next k-combination of `0..n` in lexicographic order; false when done.
fn next_combination(comb: &mut [usize], n: usize) -> bool {
    let k = comb.len();
    let mut i = k;
    while i > 0 {
        i -= 1;
        if comb[i] < n - k + i {
            comb[i] += 1;
            for j in i + 1..k {
                comb[j] = comb[j - 1] + 1;
            }
            return true;
        }
    }
    false
}

/// The molecular graph as RDKit's ring finder sees it.
struct Graph<'a> {
    neighbors: &'a [Vec<(usize, usize)>],
    bonds: Vec<(usize, usize)>,
}

type Invariant = Vec<u64>;

impl Graph<'_> {
    fn n_atoms(&self) -> usize {
        self.neighbors.len()
    }

    fn bond_between(&self, i: usize, j: usize) -> usize {
        self.neighbors[i]
            .iter()
            .find(|(a, _)| *a == j)
            .map(|(_, b)| *b)
            .expect("ring atoms are bonded")
    }

    fn ring_bonds(&self, ring: &[usize]) -> Vec<usize> {
        (0..ring.len())
            .map(|k| self.bond_between(ring[k], ring[(k + 1) % ring.len()]))
            .collect()
    }

    fn invariant(&self, ring: &[usize]) -> Invariant {
        let mut bits = vec![0u64; self.n_atoms().div_ceil(64)];
        for &a in ring {
            bits[a / 64] |= 1 << (a % 64);
        }
        bits
    }

    /// `trimBonds`.
    fn trim_bonds(
        &self,
        cand: usize,
        changed: &mut VecDeque<usize>,
        degrees: &mut [i32],
        active: &mut [bool],
    ) {
        for &(o, b) in &self.neighbors[cand] {
            if !active[b] {
                continue;
            }
            if degrees[o] <= 2 {
                changed.push_back(o);
            }
            active[b] = false;
            degrees[o] -= 1;
            degrees[cand] -= 1;
        }
    }

    /// `smallestRingsBfs`: all smallest rings through `root`.
    fn smallest_rings_bfs(
        &self,
        root: usize,
        rings: &mut Vec<Vec<usize>>,
        active: &[bool],
        forbidden: &[usize],
    ) -> usize {
        const WHITE: u8 = 0;
        const GRAY: u8 = 1;
        const BLACK: u8 = 2;
        let n = self.n_atoms();
        let mut done = vec![WHITE; n];
        for &f in forbidden {
            done[f] = BLACK;
        }
        let mut parents = vec![usize::MAX; n];
        let mut depths = vec![0usize; n];
        let mut queue = VecDeque::from([root]);
        let mut cur_size = usize::MAX;
        while let Some(curr) = queue.pop_front() {
            done[curr] = BLACK;
            let depth = depths[curr] + 1;
            if depth > cur_size {
                break;
            }
            for &(nbr, b) in &self.neighbors[curr] {
                if !active[b] || done[nbr] == BLACK || parents[curr] == nbr {
                    continue;
                }
                if done[nbr] == WHITE {
                    parents[nbr] = curr;
                    done[nbr] = GRAY;
                    depths[nbr] = depth;
                    queue.push_back(nbr);
                } else {
                    let mut ring = vec![nbr];
                    let mut parent = parents[nbr];
                    while parent != usize::MAX && parent != root {
                        ring.push(parent);
                        parent = parents[parent];
                    }
                    ring.insert(0, curr);
                    parent = parents[curr];
                    while parent != usize::MAX {
                        if ring.contains(&parent) {
                            ring.clear();
                            break;
                        }
                        ring.insert(0, parent);
                        parent = parents[parent];
                    }
                    if ring.len() > 1 {
                        if ring.len() <= cur_size {
                            cur_size = ring.len();
                            rings.push(ring);
                        } else {
                            return rings.len();
                        }
                    }
                }
            }
        }
        rings.len()
    }

    fn mark_useless_d2s(&self, root: usize, forb: &mut [bool], degrees: &[i32], active: &[bool]) {
        for &(o, b) in &self.neighbors[root] {
            if active[b] && !forb[o] && degrees[o] == 2 {
                forb[o] = true;
                self.mark_useless_d2s(o, forb, degrees, active);
            }
        }
    }

    fn pick_d2_nodes(&self, frag: &[usize], degrees: &[i32], active: &[bool]) -> Vec<usize> {
        let mut d2 = Vec::new();
        let mut forb = vec![false; self.n_atoms()];
        while let Some(&root) = frag.iter().find(|&&a| degrees[a] == 2 && !forb[a]) {
            d2.push(root);
            forb[root] = true;
            self.mark_useless_d2s(root, &mut forb, degrees, active);
        }
        d2
    }

    fn add_ring_marks(&self, ring: &[usize], ring_bonds: &mut [bool], ring_atoms: &mut [bool]) {
        for b in self.ring_bonds(ring) {
            ring_bonds[b] = true;
        }
        for &a in ring {
            ring_atoms[a] = true;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn find_rings_d2_nodes(
        &self,
        res: &mut Vec<Vec<usize>>,
        invars: &mut HashSet<Invariant>,
        d2nodes: &[usize],
        degrees: &mut [i32],
        active: &mut [bool],
        ring_bonds: &mut [bool],
        ring_atoms: &mut [bool],
    ) {
        // std::map keyed by the ring bitset: iteration order = bitset order.
        let mut dup_d2_cands: BTreeMap<Vec<bool>, Vec<usize>> = BTreeMap::new();
        let mut dup_map: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for &cand in d2nodes {
            let mut srings = Vec::new();
            self.smallest_rings_bfs(cand, &mut srings, active, &[]);
            for nring in &srings {
                let invr = self.invariant(nring);
                let key = bitset_key(&invr, self.n_atoms());
                let dups = dup_d2_cands.entry(key).or_default();
                if !invars.contains(&invr) {
                    res.push(nring.clone());
                    invars.insert(invr);
                    self.add_ring_marks(nring, ring_bonds, ring_atoms);
                } else {
                    for &other in dups.iter() {
                        dup_map.entry(cand).or_default().push(other);
                        dup_map.entry(other).or_default().push(cand);
                    }
                }
                dups.push(cand);
            }
            if srings.is_empty() {
                let mut changed = VecDeque::from([cand]);
                while let Some(c) = changed.pop_front() {
                    self.trim_bonds(c, &mut changed, degrees, active);
                }
            }
        }
        // findSSSRforDupCands.
        for dup_cands in dup_d2_cands.values() {
            if dup_cands.len() <= 1 {
                continue;
            }
            let mut nrings = Vec::new();
            let mut min_size = usize::MAX;
            for &dup in dup_cands {
                let mut degrees_copy = degrees.to_vec();
                let mut active_copy = active.to_vec();
                let mut changed = VecDeque::new();
                let others = dup_map.get(&dup).expect("duplicate could not be found");
                for &d in others {
                    self.trim_bonds(d, &mut changed, &mut degrees_copy, &mut active_copy);
                }
                let mut srings = Vec::new();
                self.smallest_rings_bfs(dup, &mut srings, &active_copy, &[]);
                for r in srings {
                    min_size = min_size.min(r.len());
                    nrings.push(r);
                }
            }
            for r in nrings {
                if r.len() == min_size {
                    let invr = self.invariant(&r);
                    if invars.insert(invr) {
                        res.push(r);
                    }
                }
            }
        }
    }

    fn find_rings_d3_node(
        &self,
        res: &mut Vec<Vec<usize>>,
        invars: &mut HashSet<Invariant>,
        cand: usize,
        active: &[bool],
    ) {
        let mut srings = Vec::new();
        let nsmall = self.smallest_rings_bfs(cand, &mut srings, active, &[]);
        let mut push_new = |rings: Vec<Vec<usize>>, res: &mut Vec<Vec<usize>>| {
            for r in rings {
                let invr = self.invariant(&r);
                if invars.insert(invr) {
                    res.push(r);
                }
            }
        };
        push_new(srings.clone(), res);
        if nsmall >= 3 {
            return;
        }
        let active_nbrs: Vec<usize> = self.neighbors[cand]
            .iter()
            .filter(|(_, b)| active[*b])
            .map(|(a, _)| *a)
            .take(3)
            .collect();
        assert!(active_nbrs.len() == 3, "neighbor not found");
        let (n1, n2, n3) = (active_nbrs[0], active_nbrs[1], active_nbrs[2]);
        if nsmall == 2 {
            let in_both = |x: usize| srings[0].contains(&x) && srings[1].contains(&x);
            let f = [n1, n2, n3]
                .into_iter()
                .find(|&x| in_both(x))
                .expect("third ring not found");
            let mut trings = Vec::new();
            self.smallest_rings_bfs(cand, &mut trings, active, &[f]);
            push_new(trings, res);
        } else if nsmall == 1 {
            let (f1, f2) = if !srings[0].contains(&n1) {
                (n2, n3)
            } else if !srings[0].contains(&n2) {
                (n1, n3)
            } else if !srings[0].contains(&n3) {
                (n1, n2)
            } else {
                panic!("rings not found")
            };
            let mut trings = Vec::new();
            self.smallest_rings_bfs(cand, &mut trings, active, &[f2]);
            push_new(trings, res);
            let mut trings = Vec::new();
            self.smallest_rings_bfs(cand, &mut trings, active, &[f1]);
            push_new(trings, res);
        }
    }

    /// `_atomSearchBFS`.
    fn atom_search_bfs(
        &self,
        start: usize,
        end: usize,
        ring_atoms: &[bool],
        invars: &HashSet<Invariant>,
    ) -> Option<Vec<usize>> {
        let mut queue: VecDeque<Vec<usize>> = VecDeque::from([vec![start]]);
        while let Some(path) = queue.pop_front() {
            let curr = *path.last().unwrap();
            for &(nbr, _) in &self.neighbors[curr] {
                if nbr == end {
                    if curr != start {
                        let mut nv = path.clone();
                        nv.push(nbr);
                        if !invars.contains(&self.invariant(&nv)) {
                            return Some(nv);
                        }
                    }
                } else if ring_atoms[nbr] && !path.contains(&nbr) {
                    let mut nv = path.clone();
                    nv.push(nbr);
                    queue.push_back(nv);
                }
            }
        }
        None
    }

    /// Connected components, atoms in increasing index order (`getMolFrags`).
    fn fragments(&self) -> Vec<Vec<usize>> {
        let n = self.n_atoms();
        let mut label = vec![usize::MAX; n];
        let mut n_frags = 0;
        for start in 0..n {
            if label[start] != usize::MAX {
                continue;
            }
            let mut stack = vec![start];
            label[start] = n_frags;
            while let Some(a) = stack.pop() {
                for &(o, _) in &self.neighbors[a] {
                    if label[o] == usize::MAX {
                        label[o] = n_frags;
                        stack.push(o);
                    }
                }
            }
            n_frags += 1;
        }
        let mut frags = vec![Vec::new(); n_frags];
        for (a, &l) in label.iter().enumerate() {
            frags[l].push(a);
        }
        frags
    }

    /// `MolOps::findSSSR`; returns the rings and the extra rings removed by
    /// `removeExtraRings` (used by `symmetrizeSSSR`).
    fn find_sssr(&self) -> (Vec<Vec<usize>>, Vec<Vec<usize>>) {
        let n = self.n_atoms();
        let nb = self.bonds.len();
        let mut active = vec![true; nb];
        let mut degrees: Vec<i32> = self.neighbors.iter().map(|v| v.len() as i32).collect();
        let mut invars: HashSet<Invariant> = HashSet::new();
        let mut ring_atoms = vec![false; n];
        let mut ring_bonds = vec![false; nb];
        let mut res = Vec::new();
        let mut extras = Vec::new();
        for frag in self.fragments() {
            if frag.len() < 3 {
                continue;
            }
            let mut changed = VecDeque::new();
            let mut nbnds = 0usize;
            for &a in &frag {
                nbnds += degrees[a] as usize;
                if degrees[a] < 2 {
                    changed.push_back(a);
                }
            }
            nbnds /= 2;
            if nbnds < frag.len() {
                continue;
            }
            let mut done = vec![false; n];
            let mut n_done = 0usize;
            let mut frag_res: Vec<Vec<usize>> = Vec::new();
            while n_done + 3 <= frag.len() {
                while let Some(c) = changed.pop_front() {
                    if !done[c] {
                        done[c] = true;
                        n_done += 1;
                        self.trim_bonds(c, &mut changed, &mut degrees, &mut active);
                    }
                }
                let d2nodes = self.pick_d2_nodes(&frag, &degrees, &active);
                if !d2nodes.is_empty() {
                    self.find_rings_d2_nodes(
                        &mut frag_res,
                        &mut invars,
                        &d2nodes,
                        &mut degrees,
                        &mut active,
                        &mut ring_bonds,
                        &mut ring_atoms,
                    );
                    for &d in &d2nodes {
                        done[d] = true;
                        n_done += 1;
                        self.trim_bonds(d, &mut changed, &mut degrees, &mut active);
                    }
                } else if n_done + 3 <= frag.len() {
                    let Some(&cand) = frag.iter().find(|&&a| degrees[a] == 3) else {
                        break;
                    };
                    self.find_rings_d3_node(&mut frag_res, &mut invars, cand, &active);
                    done[cand] = true;
                    n_done += 1;
                    self.trim_bonds(cand, &mut changed, &mut degrees, &mut active);
                }
            }
            let nexpt = nbnds + 1 - frag.len();
            if frag_res.len() < nexpt {
                // RDKit scans bond indices 0..nbnds (the fragment's bond count).
                let next_possible = |ring_bonds: &[bool], ring_atoms: &[bool], dead: &[bool]| {
                    (0..nbnds.min(nb)).find(|&i| {
                        let (a, b) = self.bonds[i];
                        !ring_bonds[i] && !dead[i] && ring_atoms[a] && ring_atoms[b]
                    })
                };
                let mut dead = vec![false; nb];
                // The first scan in RDKit ignores dead bonds (none yet).
                let mut possible = next_possible(&ring_bonds, &ring_atoms, &dead);
                while let Some(bi) = possible {
                    let (a, b) = self.bonds[bi];
                    match self.atom_search_bfs(a, b, &ring_atoms, &invars) {
                        Some(ring) => {
                            let invr = self.invariant(&ring);
                            if invars.insert(invr) {
                                self.add_ring_marks(&ring, &mut ring_bonds, &mut ring_atoms);
                                frag_res.push(ring);
                            }
                        }
                        None => dead[bi] = true,
                    }
                    possible = next_possible(&ring_bonds, &ring_atoms, &dead);
                }
                assert!(
                    frag_res.len() >= nexpt,
                    "could not find the expected number of rings (RDKit falls back \
                     to fastFindRings; not supported)"
                );
            }
            if frag_res.len() > nexpt {
                extras.extend(self.remove_extra_rings(&mut frag_res));
            }
            res.extend(frag_res);
        }
        (res, extras)
    }

    /// `removeExtraRings`; returns the removed rings.
    fn remove_extra_rings(&self, res: &mut Vec<Vec<usize>>) -> Vec<Vec<usize>> {
        res.sort_by_key(|r| r.len());
        let nb = self.bonds.len();
        let brings: Vec<Vec<usize>> = res.iter().map(|r| self.ring_bonds(r)).collect();
        let bits: Vec<Vec<bool>> = brings
            .iter()
            .map(|br| {
                let mut v = vec![false; nb];
                for &b in br {
                    v[b] = true;
                }
                v
            })
            .collect();
        let subset = |x: &[bool], u: &[bool]| x.iter().zip(u).all(|(&a, &b)| !a || b);
        let mut avail = vec![true; res.len()];
        let mut keep = vec![false; res.len()];
        let mut union = vec![false; nb];
        for i in 0..res.len() {
            if subset(&bits[i], &union) {
                avail[i] = false;
            }
            if !avail[i] {
                continue;
            }
            or_into(&mut union, &bits[i]);
            keep[i] = true;
            let mut consider: Vec<bool> = (0..res.len())
                .map(|j| j > i && avail[j] && brings[j].len() == brings[i].len())
                .collect();
            while consider.iter().any(|&c| c) {
                let mut best_j = i + 1;
                let mut best_overlap: i64 = -1;
                let mut j = i + 1;
                while j < res.len() && brings[j].len() == brings[i].len() {
                    if consider[j] && avail[j] {
                        let overlap = bits[j]
                            .iter()
                            .zip(&union)
                            .filter(|(a, b)| **a && **b)
                            .count() as i64;
                        if overlap > best_overlap {
                            best_overlap = overlap;
                            best_j = j;
                        }
                    }
                    j += 1;
                }
                consider[best_j] = false;
                if !subset(&bits[best_j], &union) {
                    keep[best_j] = true;
                    or_into(&mut union, &bits[best_j]);
                }
                avail[best_j] = false;
            }
        }
        let all = std::mem::take(res);
        let mut extras = Vec::new();
        for (r, k) in all.into_iter().zip(keep) {
            if k {
                res.push(r);
            } else {
                extras.push(r);
            }
        }
        extras
    }

    /// `MolOps::symmetrizeSSSR`.
    fn symmetrized_sssr(&self) -> Vec<Vec<usize>> {
        let (sssr, extras) = self.find_sssr();
        let mut res = sssr.clone();
        let bond_sssr: Vec<Vec<usize>> = sssr.iter().map(|r| self.ring_bonds(r)).collect();
        let mut bond_counts = vec![0u32; self.bonds.len()];
        for r in &bond_sssr {
            for &b in r {
                bond_counts[b] += 1;
            }
        }
        for extra in &extras {
            let extra_bonds = self.ring_bonds(extra);
            for ring in &bond_sssr {
                if ring.len() != extra_bonds.len() {
                    continue;
                }
                let mut share = false;
                let mut replaces_all_unique = true;
                for &b in ring {
                    let count = bond_counts[b];
                    if count == 1 || !share {
                        if extra_bonds.contains(&b) {
                            share = true;
                        } else if count == 1 {
                            replaces_all_unique = false;
                        }
                    }
                }
                if share && replaces_all_unique {
                    res.push(extra.clone());
                    break;
                }
            }
        }
        res
    }
}

fn or_into(union: &mut [bool], bits: &[bool]) {
    for (u, &b) in union.iter_mut().zip(bits) {
        *u |= b;
    }
}

/// Key ordered like `boost::dynamic_bitset` `operator<` (std::map order):
/// lexicographic from the most significant bit (highest atom index) down.
fn bitset_key(invr: &[u64], n: usize) -> Vec<bool> {
    (0..n)
        .rev()
        .map(|a| invr[a / 64] >> (a % 64) & 1 == 1)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ff::chem::{Atom, Bond};

    /// Molecule from heavy-atom bonds `(i, j, order)`; hydrogens are added
    /// to complete C (4) and N (3) valences.
    fn mol(elements: &[u8], bonds: &[(usize, usize, u8)]) -> Molecule {
        let atom = |e| Atom {
            element: e,
            formal_charge: 0,
            name: String::new(),
        };
        let mut m = Molecule {
            atoms: elements.iter().map(|&e| atom(e)).collect(),
            bonds: bonds
                .iter()
                .map(|&(i, j, order)| Bond { i, j, order })
                .collect(),
            ..Default::default()
        };
        for (a, &e) in elements.iter().enumerate() {
            let full = match e {
                6 => 4,
                7 => 3,
                _ => 0,
            };
            let used: u8 = m
                .bonds
                .iter()
                .filter(|b| b.i == a || b.j == a)
                .map(|b| b.order)
                .sum();
            for _ in used..full {
                m.atoms.push(atom(1));
                let h = m.atoms.len() - 1;
                m.bonds.push(Bond {
                    i: a,
                    j: h,
                    order: 1,
                });
            }
        }
        m
    }

    #[test]
    fn cubane_has_six_symmetrized_rings() {
        // C12C3C4C1C5C2C3C45
        let bonds = [
            (0, 1, 1),
            (1, 2, 1),
            (2, 3, 1),
            (3, 0, 1),
            (3, 4, 1),
            (4, 5, 1),
            (5, 0, 1),
            (5, 6, 1),
            (6, 1, 1),
            (6, 7, 1),
            (7, 2, 1),
            (7, 4, 1),
        ];
        let p = Perception::new(&mol(&[6; 8], &bonds));
        assert_eq!(p.rings.len(), 6);
        assert!(p.atom_ring_count[..8].iter().all(|&c| c == 3));
        assert!(p.min_ring_size[..8].iter().all(|&n| n == 4));
        assert!(p.ring_bond_count[..8].iter().all(|&x| x == 3));
    }

    #[test]
    fn benzene_kekule_is_aromatic_and_pyrrole_is_not() {
        let ring6 = [
            (0, 1, 2),
            (1, 2, 1),
            (2, 3, 2),
            (3, 4, 1),
            (4, 5, 2),
            (5, 0, 1),
        ];
        let p = Perception::new(&mol(&[6; 6], &ring6));
        assert!(p.aromatic_atom[..6].iter().all(|&a| a));
        assert!(p.aromatic_atom[6..].iter().all(|&a| !a));
        assert_eq!(p.aromatic_bond.iter().filter(|&&a| a).count(), 6);
        let ring5 = [(0, 1, 2), (1, 2, 1), (2, 3, 2), (3, 4, 1), (4, 0, 1)];
        let p = Perception::new(&mol(&[6, 6, 6, 6, 7], &ring5));
        assert!(p.aromatic_atom.iter().all(|&a| !a));
    }
}
