"""Read the subset of a Q topology file used by the reference fixtures.

Mirrors the record structure of Q `topo.f90::topo_read` (QGPU revision
c783d270): each list-directed read starts on a new line, consumes as many
lines as it needs, and discards the remainder of its last line. Neighbour
bit lists use Q's fixed `(80i1)` format with `max_nbr_range = 25`.

After the long-range exclusion list, residue, molecule and atom-type-name
records are skipped; for version >= 4 topologies the solvent type, boundary
and (sphere) excluded-atom flags are read. Bonded lists keep solvent terms;
`n*_solute` give Q's solute counts. This parser is input preparation only:
Q's own dumped lists are the oracle for pair membership and exclusion.
"""
from dataclasses import dataclass, field
from pathlib import Path

MAX_NBR_RANGE = 25


class Records:
    def __init__(self, text):
        self.lines = text.splitlines()
        self.pos = 0

    def line(self):
        if self.pos >= len(self.lines):
            raise ValueError("Unexpected end of topology")
        line = self.lines[self.pos]
        self.pos += 1
        return line

    def skip(self):
        self.line()

    def items(self, count, kind=float):
        values = []
        while len(values) < count:
            values.extend(self.line().split())
        return [kind(v) for v in values[:count]]

    def leading(self, count, kind=int):
        """Optional leading values of one line (Q's iostat-tolerant reads)."""
        words = self.line().split()
        out = []
        for word in words[:count]:
            try:
                out.append(kind(word))
            except ValueError:
                break
        return out

    def bits(self, count):
        digits = []
        while len(digits) < count:
            digits.extend(self.line()[:80].ljust(80, "0"))
        return [d == "1" for d in digits[:count]]


@dataclass
class Topology:
    natom: int
    nat_solute: int
    coordinates: list
    iac: list
    bonds: list
    bond_codes: dict
    angles: list
    angle_codes: dict
    torsions: list
    torsion_codes: dict
    impropers: list
    improper_codes: dict
    charges: list
    charge_groups: list
    rule: int
    el14_scale: float
    coulomb: float
    masses: list
    avdw: list
    bvdw: list
    lj2: list
    list14: set = field(default_factory=set)
    listex: set = field(default_factory=set)
    ff_type: int = 1
    nbonds_solute: int = None
    nangles_solute: int = None
    ntors_solute: int = None
    nimps_solute: int = None
    ncgp_solute: int = None
    switch_atoms: bool = True
    boundary: str = None
    excluded: set = field(default_factory=set)
    long14: set = field(default_factory=set)
    longex: set = field(default_factory=set)
    sphere: dict = None          # rexcl_o, rwat, xpcent, xwcent (sphere boundary)
    molecules: list = None       # istart_mol: one-based first atom of each molecule


def _pairs_from_bits(bits, nat_solute):
    pairs = set()
    for j in range(nat_solute):
        for i in range(MAX_NBR_RANGE):
            if bits[j * MAX_NBR_RANGE + i]:
                pairs.add((j + 1, j + 1 + i + 1))
    return pairs


def read(path):
    r = Records(Path(path).read_text())
    ff_type = 1
    version = None
    if r.line().strip() == "Q topology file":
        while True:
            words = r.line().split()
            key = words[0].upper() if words else ""
            if key == "FF_TYPE":
                ff_type = int(words[1])
            if key == "VERSION":
                version = float(words[1])
            if key == "END":
                break
    counts = r.leading(2)
    natom = counts[0]
    nat_solute = counts[1] if len(counts) > 1 else natom
    xyz = r.items(3 * natom)
    coordinates = [xyz[3 * k:3 * k + 3] for k in range(natom)]
    r.skip()
    iac = r.items(natom, int)

    nbonds, *rest = r.leading(2)
    nbonds_solute = rest[0] if rest else nbonds
    raw = r.items(3 * nbonds, int)
    bonds = [tuple(raw[3 * k:3 * k + 3]) for k in range(nbonds)]
    nbondcod = r.items(1, int)[0]
    bond_codes = {}
    for _ in range(nbondcod):
        words = r.line().split()
        bond_codes[int(words[0])] = (float(words[1]), float(words[2]))

    nangles, *rest = r.leading(2)
    nangles_solute = rest[0] if rest else nangles
    raw = r.items(4 * nangles, int)
    angles = [tuple(raw[4 * k:4 * k + 4]) for k in range(nangles)]
    angle_codes = {}
    for _ in range(r.items(1, int)[0]):
        words = r.line().split()
        angle_codes[int(words[0])] = (float(words[1]), float(words[2]))   # fk, ang0 (degrees)
    ntors, *rest = r.leading(2)
    ntors_solute = rest[0] if rest else ntors
    raw = r.items(5 * ntors, int)
    torsions = [tuple(raw[5 * k:5 * k + 5]) for k in range(ntors)]
    torsion_codes = {}
    for _ in range(r.items(1, int)[0]):
        code, fk, rmult, deltor, paths = r.items(5)
        torsion_codes[int(code)] = (fk, rmult, deltor, paths)              # deltor in degrees
    nimps, *rest = r.leading(2)
    nimps_solute = rest[0] if rest else nimps
    raw = r.items(5 * nimps, int)
    impropers = [tuple(raw[5 * k:5 * k + 5]) for k in range(nimps)]
    improper_codes = {}
    for _ in range(r.leading(1)[0]):
        code, fk, imp0 = r.items(3)
        improper_codes[int(code)] = (fk, imp0)                               # imp0 in degrees

    ncrg = r.leading(1)[0]
    if ncrg != natom:
        raise ValueError("Charge count differs from atom count")
    charges = r.items(natom)
    ncgp, *rest = r.leading(3)
    ncgp_solute = rest[0] if rest else ncgp
    switch_atoms = rest[1] != 0 if len(rest) > 1 else True
    charge_groups = []
    for _ in range(ncgp):
        n, switch = r.items(2, int)
        charge_groups.append((switch, r.items(n, int)))

    natyps = r.items(1, int)[0]
    rule = r.items(1, int)[0]
    scales = r.leading(2, float)
    el14_scale = scales[0]
    coulomb = scales[1] if len(scales) > 1 and scales[1] > 0 else 332.0
    r.skip()
    masses = r.items(natyps)
    avdw, bvdw = [], []
    for _ in range(3):
        r.skip()
        avdw.append(r.items(natyps))
        r.skip()
        bvdw.append(r.items(natyps))
    nlj2 = r.items(1, int)[0]
    lj2 = [tuple(r.items(2, int)) for _ in range(nlj2)]

    r.items(1, int)
    list14 = _pairs_from_bits(r.bits(MAX_NBR_RANGE * nat_solute), nat_solute) if nat_solute else set()
    long14 = set()
    for _ in range(r.items(1, int)[0]):
        i, j = r.items(2, int)
        long14.add((min(i, j), max(i, j)))
    list14 |= long14
    r.items(1, int)
    listex = _pairs_from_bits(r.bits(MAX_NBR_RANGE * nat_solute), nat_solute) if nat_solute else set()
    longex = set()
    for _ in range(r.items(1, int)[0]):
        i, j = r.items(2, int)
        longex.add((min(i, j), max(i, j)))
    listex |= longex

    boundary, excluded, sphere, molecules = _boundary(r, natyps, version, natom)
    return Topology(natom, nat_solute, coordinates, iac, bonds, bond_codes, angles, angle_codes, torsions,
                    torsion_codes, impropers, improper_codes, charges, charge_groups, rule, el14_scale, coulomb, masses,
                    avdw, bvdw, lj2, list14, listex, ff_type, nbonds_solute, nangles_solute, ntors_solute,
                    nimps_solute, ncgp_solute, switch_atoms, boundary, excluded, long14, longex, sphere, molecules)


def _boundary(r, natyps, version, natom):
    """Residue/molecule/type-name records (skipped), then solvent type,
    boundary and the sphere's excluded-atom flags (topo.f90 order)."""
    if version is None or version < 4 or r.pos >= len(r.lines):
        return None, set(), None, None
    line = r.line()
    if line.strip() == "":
        line = r.line()
    nres = int(line.split()[0])
    if nres > 0:
        r.items(nres, int)
    r.skip()
    r.pos += (nres + 15) // 16
    nmol = r.items(1, int)[0]
    molecules = r.items(nmol, int) if nmol > 0 else []
    r.skip()
    r.pos += (natyps + 7) // 8
    r.skip()
    r.pos += (natyps + 12) // 13
    r.items(1, int)                                  # solvent type
    words = r.line().split()
    if words and words[0] == "PBC":
        return "PBC", set(), None, molecules
    # rexcl_o, rwat (topo.f90; before version 5.01: rexcl_o, rexcl_i, rwat)
    radii = [float(v) for v in words[:3 if version < 5.01 else 2]]
    solute_centre = r.items(3)
    solvent_centre = r.items(3)
    nexats = r.leading(1)[0]
    flags = []
    while len(flags) < natom:                        # Fortran (80l1)
        flags.extend(r.line()[:80].ljust(80, "F"))
    flags = flags[:natom]
    excluded = {k + 1 for k, f in enumerate(flags) if f.upper() == "T"}
    if len(excluded) != nexats:
        raise ValueError("Excluded-atom count differs from its flags")
    sphere = {"rexcl_o": radii[0], "rwat": radii[-1], "xpcent": solute_centre, "xwcent": solvent_centre}
    return "sphere", excluded, sphere, molecules


def ljcod(top, i, j):
    """Q's ljcod(iac(i), iac(j)): 2 for listed type-2 type pairs, else 1."""
    a, b = top.iac[i - 1], top.iac[j - 1]
    return 2 if (a, b) in top.lj2 or (b, a) in top.lj2 else 1


def solute_pairs(top, rcut=99.0, qatoms=()):
    """Solute pair list following Q md.f90::nbpplist for a sphere without Q atoms.

    Requires every charge-group switch-atom distance to lie within the cutoff,
    so the cutoff never removes a pair. Returns {(i, j): LJcod} with i < j,
    one-based. Q atoms (one-based topology indices in `qatoms`) are skipped,
    as in nbpplist; atoms of groups whose switch atom is excluded take no pairs.
    """
    if top.natom != top.nat_solute:
        raise ValueError("Solvent is not supported by this system input")
    check_listed_ranges(top)
    groups = top.charge_groups
    for gi, (si, _) in enumerate(groups):
        for sj, _ in groups[gi:]:
            d2 = sum((a - b) ** 2 for a, b in zip(top.coordinates[si - 1], top.coordinates[sj - 1]))
            if d2 > rcut * rcut:
                raise ValueError("Cutoff removes charge-group pairs; not supported")
    pairs = {}
    qset = set(qatoms) | inactive_atoms(top)
    for i in range(1, top.natom + 1):
        for j in range(i + 1, top.natom + 1):
            if i in qset or j in qset or (i, j) in top.listex:
                continue
            code = ljcod(top, i, j)
            ti, tj = top.iac[i - 1] - 1, top.iac[j - 1] - 1
            if (top.charges[i - 1] * top.charges[j - 1] == 0
                    and top.avdw[code - 1][ti] * top.avdw[code - 1][tj] == 0
                    and top.bvdw[code - 1][ti] * top.bvdw[code - 1][tj] == 0):
                continue
            pairs[(i, j)] = 3 if (i, j) in top.list14 else code
    return pairs


def solute_pairs_groups(top, rcut=99.0, qatoms=()):
    """Solute pair list following Q md.f90::nbpplis2 (sphere, no switch atoms).

    Charge-group pairs are skipped when either group's switch atom is
    excluded, and kept when any atom pair is within the cutoff. There is no
    zero-interaction skip (unlike nbpplist). Q consults the bit lists within
    MAX_NBR_RANGE and the long lists beyond; the merged sets used here are
    equivalent because check_listed_ranges rejects in-range long entries.
    Returns {(i, j): LJcod} with i < j, one-based; 1-4 pairs have class 3.
    """
    if top.boundary == "PBC":
        raise ValueError("Periodic boxes are not supported")
    check_listed_ranges(top)
    qset = set(qatoms)
    groups = top.charge_groups[:top.ncgp_solute]
    rcut2 = rcut * rcut
    xyz = top.coordinates
    pairs = {}
    for ig, (si, gi) in enumerate(groups, start=1):
        if si in top.excluded:
            continue
        for jg, (sj, gj) in enumerate(groups, start=1):
            if (ig > jg and (ig + jg) % 2 == 0) or (ig < jg and (ig + jg) % 2 == 1):
                continue
            if sj in top.excluded:
                continue
            if not any(sum((a - b) ** 2 for a, b in zip(xyz[i - 1], xyz[j - 1])) <= rcut2
                       for i in gi for j in gj):
                continue
            for i in gi:
                if i in qset:
                    continue
                for j in gj:
                    if j in qset or (ig == jg and i >= j):
                        continue
                    key = (min(i, j), max(i, j))
                    if key in top.listex:
                        continue
                    pairs[key] = 3 if key in top.list14 else ljcod(top, i, j)
    return pairs


def solute_topology(top):
    """The solute part of a solvated topology: solute atoms, Q's solute
    bonded counts and solute charge groups. Excluded flags are kept."""
    import copy
    out = copy.copy(top)
    n = top.nat_solute
    out.natom = n
    out.coordinates, out.iac, out.charges = top.coordinates[:n], top.iac[:n], top.charges[:n]
    out.bonds, out.angles = top.bonds[:top.nbonds_solute], top.angles[:top.nangles_solute]
    out.torsions, out.impropers = top.torsions[:top.ntors_solute], top.impropers[:top.nimps_solute]
    out.charge_groups = top.charge_groups[:top.ncgp_solute]
    out.nbonds_solute, out.nangles_solute = len(out.bonds), len(out.angles)
    out.ntors_solute, out.nimps_solute, out.ncgp_solute = len(out.torsions), len(out.impropers), len(out.charge_groups)
    out.excluded = {k for k in top.excluded if k <= n}
    if any(max(term[:-1]) > n for terms in (out.bonds, out.angles, out.torsions, out.impropers) for term in terms):
        raise ValueError("A solute bonded term references a solvent atom")
    return out


def inactive_atoms(top):
    """One-based atoms that take no ordinary pairs in Q: solute atoms in no
    solute charge group (Qprep leaves excluded atoms out of the groups),
    members of groups whose switch atom is excluded (nbpplist, nbpplis2,
    nbpwlis2) and all atoms of waters whose oxygen is excluded (nbpwlis2,
    nbwwlist)."""
    groups = top.charge_groups[:top.ncgp_solute]
    grouped = {a for _, atoms in groups for a in atoms}
    dropped = {a for switch, atoms in groups if switch in top.excluded for a in atoms}
    wet = {a for w in waters(top) if w[0] in top.excluded for a in w}
    return (set(range(1, top.nat_solute + 1)) - grouped) | dropped | wet


def waters(top):
    """Solvent molecules as one-based (O, H1, H2) triples. Q's 3-site water
    loops take atom nat_solute + 3w - 2 as the oxygen."""
    nsolv = top.natom - top.nat_solute
    if nsolv % 3:
        raise ValueError("Only 3-site water solvents are supported")
    out = [tuple(range(top.nat_solute + 3 * w + 1, top.nat_solute + 3 * w + 4)) for w in range(nsolv // 3)]
    for o, h1, h2 in out:
        mo, m1, m2 = (top.masses[top.iac[a - 1] - 1] for a in (o, h1, h2))
        if not (mo > 4.0 and m1 < 4.0 and m2 < 4.0):
            raise ValueError("Solvent atoms are not ordered O, H, H")
    return out


def solvent_pair_counts(top, positions, rcut=99.0, qatoms=()):
    """Q's solute-water (nbpwlis2: 3 per non-Q atom of each kept group and
    water) and water-water (nbwwlist: 9 per kept water pair) atom-pair counts
    for a sphere with all pairs inside the cutoff (checked)."""
    import numpy as np
    if top.switch_atoms:
        raise ValueError("Only the any-atom charge-group mode (nbpwlis2) is covered")
    ws = [w for w in waters(top) if w[0] not in top.excluded]
    groups = [atoms for switch, atoms in top.charge_groups[:top.ncgp_solute] if switch not in top.excluded]
    x = np.asarray(positions, dtype=float)
    pts = x[np.array([a for g in groups for a in g] + [w[0] for w in ws]) - 1]
    if 2 * np.sqrt(((pts - pts.mean(0)) ** 2).sum(1)).max() > rcut:
        raise ValueError("Cutoff may remove solvent pairs; not supported")
    qset = set(qatoms)
    solute = sum(1 for g in groups for a in g if a not in qset)
    return {"nbpw": 3 * solute * len(ws), "nbww_true": 9 * len(ws) * (len(ws) - 1) // 2}


def check_listed_ranges(top):
    """Q consults its bit lists within MAX_NBR_RANGE and the long lists beyond
    it; the merged Python sets match that only if long entries lie beyond."""
    if any(j - i <= MAX_NBR_RANGE for i, j in top.long14 | top.longex):
        raise ValueError("Long-range 1-4/exclusion entry within max_nbr_range is not supported")


def ordinary_pairs(top, qatoms=()):
    """Q's solute pair list for the topology's charge-group mode."""
    return solute_pairs(top, qatoms=qatoms) if top.switch_atoms else solute_pairs_groups(top, qatoms=qatoms)


def check_cutoff_coverage(top, positions, rcut=99.0):
    """Raise unless the cutoff keeps every solute charge-group pair at these
    positions (generated pair lists assume it). Q's test is the switch-atom
    distance (nbpplist) or any atom pair within the cutoff (nbpplis2)."""
    import numpy as np
    groups = top.charge_groups[:top.ncgp_solute]
    x = np.asarray(positions, dtype=float)
    atoms = sorted({a for _, members in groups for a in members}
                   | {w[0] for w in (waters(top) if top.natom > top.nat_solute else []) if w[0] not in top.excluded})
    if not atoms:
        return
    pts = x[np.array(atoms) - 1]
    if 2 * np.sqrt(((pts - pts.mean(0)) ** 2).sum(1)).max() <= rcut:
        return                                       # diameter bound covers all pairs
    if top.natom > top.nat_solute:
        raise ValueError("Cutoff may remove solvent pairs; not supported")
    if top.switch_atoms:
        s = x[np.array([sw for sw, _ in groups]) - 1]
        far = ((s[:, None] - s[None]) ** 2).sum(2) > rcut * rcut
    else:
        far = np.array([[((x[np.array(a) - 1][:, None] - x[np.array(b) - 1][None]) ** 2).sum(2).min() > rcut * rcut
                         for _, b in groups] for _, a in groups])
    if far.any():
        raise ValueError("Cutoff removes charge-group pairs; not supported")


def group_lists(top, positions, rc_pp, rc_pw, rc_ww, qatoms=()):
    """Q's sphere pair lists with cutoffs at these positions (binary64), in
    the topology's charge-group mode: nbpplis2/nbpwlis2 (any atom) or
    nbpplist/nbpwlist (switch atoms), and nbwwlist (oxygens). Returns the
    group pairs (indices into `groups`/`waters`, i <= j for pp), the atom
    pairs as arrays (zero-based i, j, class; pp with Q's exclusions, 1-4
    class and, in switch mode, zero-interaction skip), Q's counts and the
    smallest |d - rc| over the deciding distances."""
    import numpy as np
    check_listed_ranges(top)
    x = np.asarray(positions, dtype=np.float64)
    qset = set(qatoms)
    groups = [(sw, atoms) for sw, atoms in top.charge_groups[:top.ncgp_solute] if sw not in top.excluded]
    ws = [w for w in waters(top) if w[0] not in top.excluded] if top.natom > top.nat_solute else []
    margin = np.inf

    def decide(d2, rc):
        nonlocal margin
        if d2.size:
            margin = min(margin, float(np.abs(np.sqrt(d2) - rc).min()))
        return d2 <= rc * rc

    ng = len(groups)
    if top.switch_atoms:
        s = x[np.array([sw for sw, _ in groups], dtype=int) - 1]
        d2 = ((s[:, None] - s[None]) ** 2).sum(2)
    else:
        owner = np.array([g for g, (_, atoms) in enumerate(groups) for _ in atoms])
        pts = x[np.array([a for _, atoms in groups for a in atoms], dtype=int) - 1]
        d2 = np.full((ng, ng), np.inf)
        for g in range(ng):
            d = ((pts[owner == g][:, None] - pts[None]) ** 2).sum(2).min(0)
            np.minimum.at(d2[g], owner, d)
    iu = np.triu_indices(ng, 1)
    keep = decide(d2[iu], rc_pp)
    nw = len(ws)
    listed = np.eye(ng + nw, dtype=bool)                # group x group, solute groups first
    listed[iu[0][keep], iu[1][keep]] = listed[iu[1][keep], iu[0][keep]] = True
    pp_groups = [(g, g) for g in range(ng)] + list(zip(iu[0][keep].tolist(), iu[1][keep].tolist()))
    pp = {}
    for a, b in pp_groups:
        for i in groups[a][1]:
            if i in qset:
                continue
            for j in groups[b][1]:
                if j in qset or (a == b and i >= j):
                    continue
                key = (min(i, j), max(i, j))
                if key in top.listex:
                    continue
                code = ljcod(top, i, j)
                if top.switch_atoms:
                    ti, tj = top.iac[i - 1] - 1, top.iac[j - 1] - 1
                    if (top.charges[i - 1] * top.charges[j - 1] == 0
                            and top.avdw[code - 1][ti] * top.avdw[code - 1][tj] == 0
                            and top.bvdw[code - 1][ti] * top.bvdw[code - 1][tj] == 0):
                        continue
                pp[key] = 3 if key in top.list14 else code
    ox = x[np.array([w[0] for w in ws], dtype=int) - 1] if ws else np.zeros((0, 3))
    if top.switch_atoms:
        d2 = ((s[:, None] - ox[None]) ** 2).sum(2)
    else:
        d2 = np.full((ng, len(ws)), np.inf)
        for g in range(ng):
            d2[g] = ((pts[owner == g][:, None] - ox[None]) ** 2).sum(2).min(0)
    keep = decide(d2, rc_pw)
    listed[:ng, ng:] = keep
    listed[ng:, :ng] = keep.T
    pw_groups = np.argwhere(keep)
    members = [np.array([a for a in atoms if a not in qset], dtype=int) - 1 for _, atoms in groups]
    site = np.array(ws, dtype=int).reshape(-1, 3) - 1
    pw_i = np.concatenate([np.repeat(members[g], 3) for g, _ in pw_groups] or [np.zeros(0, dtype=int)])
    pw_j = np.concatenate([np.tile(site[w], len(members[g])) for g, w in pw_groups] or [np.zeros(0, dtype=int)])
    wi, wj = np.triu_indices(len(ws), 1)
    keep = decide(((ox[wi] - ox[wj]) ** 2).sum(1), rc_ww)
    wi, wj = wi[keep], wj[keep]
    listed[ng + wi, ng + wj] = listed[ng + wj, ng + wi] = True
    ww_i = np.concatenate([site[wi, a] for a in range(3) for b in range(3)] or [np.zeros(0, dtype=int)])
    ww_j = np.concatenate([site[wj, b] for a in range(3) for b in range(3)] or [np.zeros(0, dtype=int)])
    return {"groups": groups, "waters": ws, "pp_groups": pp_groups, "pw_groups": pw_groups, "ww_groups": (wi, wj),
            "pp": pp, "pw": (pw_i, pw_j), "ww": (ww_i, ww_j),
            "counts": {"nbpp": len(pp), "nbpw": len(pw_i), "nbww_true": len(ww_i)},
            "group_counts": [len(pp_groups), len(pw_groups), len(wi)], "margin": float(margin),
            "listed": listed}
