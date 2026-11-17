"""Read the supported subset of a Q FEP file and build Q-Q pair lists.

Supported sections: [FEP] (2 states), [atoms], [atom_types], [change_charges],
[change_atoms], and harmonic bonded changes: [bond_types]/[change_bonds],
[angle_types]/[change_angles] (no Urey-Bradley), [torsion_types]/
[change_torsions], [improper_types]/[change_impropers]. Anything else
(softcore, Morse bonds, couplings, exceptions, el_scale, excluded pairs, ...)
is rejected rather than silently ignored.

`qq_pairs` follows md.f90::make_qconn/find_bonded/nbqqlist for that subset:
per-state bond-graph distance from each Q atom over solute bonds with nonzero
code (no Q bonds without [change_bonds]); pairs farther than three bonds are
listed, distance four is 1-4 (LJcod 3); otherwise LJcod 1 with redefined Q
types (qvdw_flag) or the topology ljcod. Electrostatic scale is 1. Q's own
dumped list is the oracle; tests compare against it exactly.
"""
from dataclasses import dataclass
from pathlib import Path

SUPPORTED = {"fep", "atoms", "atom_types", "change_charges", "change_atoms", "bond_types", "change_bonds",
             "angle_types", "change_angles", "torsion_types", "change_torsions", "improper_types",
             "change_impropers", "softcore"}


@dataclass
class Fep:
    nstates: int
    atoms: dict          # q index -> topology atom (1-based)
    types: dict          # name -> (A_n, B_n, A_polar, B_polar, A_14, B_14, mass)
    charges: dict        # q index -> [charge per state]
    atom_types: dict     # q index -> [type name per state]
    bond_types: dict = None      # code -> (fk, r0)
    bonds: list = None           # [(i, j, [code per state])], topology indices
    angle_types: dict = None     # code -> (fk, theta0 degrees)
    angles: list = None
    torsion_types: dict = None   # code -> (fk, multiplicity, phase degrees)
    torsions: list = None
    improper_types: dict = None  # code -> (fk, imp0 degrees)
    impropers: list = None
    path: str = None             # source file, for the softcore lookup reader

    @property
    def qvdw(self):
        return bool(self.types)


def read(path):
    sections, current = {}, None
    for raw in Path(path).read_text().splitlines():
        line = raw.split("!")[0].split("#")[0].strip()
        if not line:
            continue
        if line.startswith("["):
            current = line.strip("[]").strip().lower()
            if current not in SUPPORTED:
                raise ValueError(f"Unsupported FEP section [{current}]")
            sections[current] = []
        elif current is None:
            raise ValueError("FEP data outside a section")
        else:
            sections[current].append(line.split())
    nstates = next(int(w[1]) for w in sections.get("fep", []) if w[0].lower() == "states")
    # Q reads only the exact key softcore_use_max_potential; its misspelling is
    # ignored by Q and accepted here for the same reason (see docs/softcore.md).
    other = [w for w in sections.get("fep", []) if w[0].lower() != "states"
             and w[0] not in ("softcore_use_max_potential", "use_softcore_max_potential")]
    if nstates != 2 or other:
        raise ValueError("Only `states 2` and the softcore option are supported in [FEP]")
    atoms = {int(w[0]): int(w[1]) for w in sections["atoms"]}
    types = {w[0]: tuple(float(v) for v in w[1:8]) for w in sections.get("atom_types", [])}
    charges = {int(w[0]): [float(v) for v in w[1:1 + nstates]] for w in sections.get("change_charges", [])}
    atom_types = {int(w[0]): w[1:1 + nstates] for w in sections.get("change_atoms", [])}
    if sorted(atoms) != list(range(1, len(atoms) + 1)):
        raise ValueError("Q atoms must be numbered 1..nqat")
    if types and set(atom_types) != set(atoms):
        raise ValueError("Every Q atom needs [change_atoms] types when [atom_types] is present")

    def table(name, width):
        out = {}
        for w in sections.get(name, []):
            if len(w) != width + 1:
                raise ValueError(f"[{name}] entries need {width} parameters (Morse/Urey-Bradley unsupported)")
            out[int(w[0])] = tuple(float(v) for v in w[1:])
        return out

    def changes(name, natoms, codes):
        out = []
        for w in sections.get(name, []):
            idx, state = [int(v) for v in w[:natoms]], [int(v) for v in w[natoms:natoms + nstates]]
            if len(w) != natoms + nstates or any(c and c not in codes for c in state):
                raise ValueError(f"Bad [{name}] entry: {w}")
            out.append((*idx, state))
        return out
    bond_types, angle_types = table("bond_types", 2), table("angle_types", 2)
    torsion_types, improper_types = table("torsion_types", 3), table("improper_types", 2)
    return Fep(nstates, atoms, types, charges, atom_types, bond_types, changes("change_bonds", 2, bond_types),
               angle_types, changes("change_angles", 3, angle_types), torsion_types,
               changes("change_torsions", 4, torsion_types), improper_types,
               changes("change_impropers", 4, improper_types), str(path))


def ordinary_topology(top, fep):
    """Copy of `top` without the ordinary terms qdyn removes (md.f90 1525-1606):
    bonds by atom pair; angles i-j-k in either direction; torsions i-j-k-l in
    either direction; impropers (non-CHARMM) by central pair j-k in either order."""
    import copy
    if top.ff_type == 3:
        raise ValueError("CHARMM improper removal is not supported")
    out = copy.deepcopy(top)
    qb = {frozenset((i, j)) for i, j, _ in fep.bonds or []}
    out.bonds = [b for b in top.bonds if frozenset(b[:2]) not in qb]
    qa = {t[:3] for t in fep.angles or []} | {t[:3][::-1] for t in fep.angles or []}
    out.angles = [a for a in top.angles if a[:3] not in qa]
    qt = {t[:4] for t in fep.torsions or []} | {t[:4][::-1] for t in fep.torsions or []}
    out.torsions = [t for t in top.torsions if t[:4] not in qt]
    qi = {frozenset(t[1:3]) for t in fep.impropers or []}
    out.impropers = [m for m in top.impropers if frozenset(m[1:3]) not in qi]
    return out


def distances(top, origin, limit=4, fep=None, state=0):
    """Bond-graph distance (1 = self) from `origin`, up to `limit`, as
    find_bonded: ordinary solute bonds (redefined ones removed) plus the Q
    bonds present in `state`."""
    bonds = top.bonds
    if fep is not None and fep.bonds:
        bonds = ordinary_topology(top, fep).bonds + [(i, j, c[state]) for i, j, c in fep.bonds]
    level = {origin: 1}
    frontier = [origin]
    for depth in range(2, limit + 1):
        nxt = []
        for a in frontier:
            for i, j, code in bonds:
                if code == 0:
                    continue
                for u, w in ((i, j), (j, i)):
                    if u == a and w not in level:
                        level[w] = depth
                        nxt.append(w)
        frontier = nxt
    return level


def qq_pairs(top, fep):
    """Per-state lists [(iq, jq, LJcod, el_scale)] with iq < jq, as Q's nbqq."""
    nq = len(fep.atoms)
    lists = []
    for state in range(fep.nstates):
        pairs = []
        for iq in range(1, nq + 1):
            level = distances(top, fep.atoms[iq], fep=fep, state=state)
            for jq in range(iq + 1, nq + 1):
                d = level.get(fep.atoms[jq], 9)
                if d <= 3:
                    continue
                if d == 4:
                    code = 3
                elif fep.qvdw:
                    code = 1
                else:
                    ti, tj = top.iac[fep.atoms[iq] - 1], top.iac[fep.atoms[jq] - 1]
                    code = 2 if (ti, tj) in top.lj2 or (tj, ti) in top.lj2 else 1
                pairs.append((iq, jq, code, 1.0))
        lists.append(pairs)
    # Q also lists ordinary atoms within three bonds of a Q atom (jq = 0);
    # those changing-connectivity entries are not supported here.
    qset = set(fep.atoms.values())
    for iq, atom in fep.atoms.items():
        for state in range(fep.nstates):
            for other, d in distances(top, atom, fep=fep, state=state).items():
                if other not in qset and d <= 3:
                    raise ValueError("Ordinary atoms bonded near Q atoms (jq=0 entries) are not supported")
    return lists


def qp_pairs(top, fep):
    """Q-ordinary list [(iq, j, LJcod, qLJcod)] as md.f90::nbqplist/nbqplis2
    (sphere, cutoff covering everything): every ordinary solute atom of a kept
    charge group (not pair-inactive) farther than three bonds from all Q atoms
    pairs with every Q atom; distance four in state 1 gives LJcod 3, otherwise
    the topology ljcod; qLJcod maps 2 to 1."""
    from q_topology import inactive_atoms
    qset = set(fep.atoms.values()) | {a for a in inactive_atoms(top) if a <= top.nat_solute}
    levels = {iq: distances(top, atom, fep=fep, state=0) for iq, atom in fep.atoms.items()}
    others = [{iq: distances(top, atom, fep=fep, state=s) for iq, atom in fep.atoms.items()}
              for s in range(1, fep.nstates)]
    pairs = []
    for j in range(1, top.nat_solute + 1):
        if j in qset or any(lv[iq].get(j, 9) <= 3 for lv in [levels, *others] for iq in fep.atoms):
            continue
        for iq in sorted(fep.atoms):
            if levels[iq].get(j, 9) == 4:
                code = 3
            else:
                ti, tj = top.iac[j - 1], top.iac[fep.atoms[iq] - 1]
                code = 2 if (ti, tj) in top.lj2 or (tj, ti) in top.lj2 else 1
            pairs.append((iq, j, code, 1 if code == 2 else code))
    return pairs


def qw_pairs(top, fep):
    """Q-water pairs [(iq, j, 1, 1)] as md.f90::nbqwlist/nonbon2_qw: every Q
    atom with every site of each water whose oxygen is not excluded. With
    redefined Q types nonbon2_qw is the Q-ordinary form (Q normal LJ set,
    water type's sc_lookup column, no 1-4); water charges are Q's crg_ow and
    crg_hw = -crg_ow/2, which must equal the topology's (checked)."""
    from q_topology import waters
    if top.natom == top.nat_solute:
        return []
    if top.lj2:
        raise ValueError("LJ type-2 pairs are not supported for Q-water")
    if not fep.qvdw:
        raise ValueError("Q-water without redefined Q types is not supported")
    ws = [w for w in waters(top) if w[0] not in top.excluded]
    import struct
    f = lambda v: struct.unpack("f", struct.pack("f", v))[0]
    for o, h1, h2 in ws:
        if not f(top.charges[h1 - 1]) == f(top.charges[h2 - 1]) == f(f(top.charges[o - 1]) / 2.0) * -1.0:
            raise ValueError("Water charges differ from Q's crg_hw = -crg_ow/2")
    return [(iq, j, 1, 1) for w in ws for j in w for iq in sorted(fep.atoms)]


def softcore_lookup(top, fep):
    """Q's sc_lookup for this FEP file (scripts/q_softcore.py, bitwise Q)."""
    import q_softcore
    return q_softcore.build_lookup(top, fep, q_softcore.read_softcore(fep.path, len(fep.atoms), fep.nstates))


def state_atom(top, fep, iq, state):
    """(charge, A_n, B_n, A_polar, B_polar, A_14, B_14) of Q atom iq in a state."""
    atom = fep.atoms[iq]
    charge = fep.charges.get(iq, [top.charges[atom - 1]] * fep.nstates)[state]
    if fep.qvdw:
        values = fep.types[fep.atom_types[iq][state]][:6]
    else:
        t = top.iac[atom - 1] - 1
        values = [v for s in range(3) for v in (top.avdw[s][t], top.bvdw[s][t])]
    return (charge, *values)
