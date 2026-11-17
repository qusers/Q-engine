"""QGPU c783d270 production softcore lookup (binary64, offsets in angstrom^6).

Adapted from Q qatom.f90, Copyright (c) 2017 Johan Aqvist, John Marelius,
Shina Caroline Lynn Kamerlin and Paul Bauer; GPLv3, see
reference/softcore/q6/LICENSE. See docs/softcore.md for the numerical contract.

No simulation/pair-list parsing is implied by read_fep_parameters: it reads
only the fields needed here and intentionally leaves other FEP sections alone.
"""
from dataclasses import dataclass
import math
from pathlib import Path
import re
import struct

QQ_THRESHOLD = struct.unpack("!f", struct.pack("!f", 1e-6))[0]


@dataclass
class Softcore:
    # None means no [softcore] section; otherwise one binary64 vector per Q atom.
    values: dict | None
    max_potential: bool = False


@dataclass
class FepParameters:
    nstates: int
    atoms: dict
    types: dict
    atom_types: dict

    @property
    def qvdw(self):
        return bool(self.atom_types)


def _sections(path):
    sections, current = {}, None
    for raw in Path(path).read_text().splitlines():
        if len(raw) > 400:
            raise ValueError("FEP lines longer than Q's 400-character reader are unsupported")
        # Q permits '*' in type names (e.g. C*); it starts a comment only after WS.
        line = re.split(r"!|(?<!\S)[#*]", raw, maxsplit=1)[0].strip()
        if not line:
            continue
        if line.startswith("["):
            end = line.find("]")
            if end < 0:
                raise ValueError("Unclosed FEP section")
            current = line[1:end].strip().lower()
            if current in sections:
                raise ValueError(f"Duplicate FEP section [{current}]")
            sections[current] = []
        elif current is None:
            raise ValueError("FEP data outside a section")
        else:
            sections[current].append(line.split())
    return sections


def _real(word):
    value = float(word.replace("D", "e").replace("d", "e"))
    if not math.isfinite(value):
        raise ValueError("Nonfinite FEP input")
    return value


def _key(rows, name, default):
    # prm_get_integer/logical_by_key compare key spelling case-sensitively.
    matches = [w for w in rows if w[0] == name]
    if len(matches) > 1 or (matches and len(matches[0]) < 2):
        raise ValueError(f"Duplicate or missing value for {name}")
    return matches[0][1] if matches else default


def _indexed(rows, count, width, convert):
    values = {}
    for w in rows:
        if len(w) < width + 1:
            raise ValueError("Missing per-state FEP values")
        i = int(w[0])
        if i in values or not 1 <= i <= count:
            raise ValueError("Duplicate or out-of-range Q index")
        values[i] = [convert(v) for v in w[1:width+1]]
    if set(values) != set(range(1, count+1)):
        raise ValueError("Values must be given for every Q atom")
    return values


def read_softcore(path, nqat, nstates):
    """Read only [softcore] and the exact [FEP] softcore_use_max_potential key.

    The misspelling use_softcore_max_potential is ignored, as in pinned Q.
    Other sections/options remain the responsibility of the main FEP parser.
    """
    if not 1 <= nstates <= 10 or nqat < 0:
        raise ValueError("Invalid Q atom/state count")
    sections = _sections(path)
    rows = sections.get("fep", [])
    if int(_key(rows, "states", "1")) != nstates:
        raise ValueError("FEP state count disagrees with caller")
    mode = _key(rows, "softcore_use_max_potential", "off")
    if mode not in ("on", "ON", "1", "off", "OFF", "0"):
        raise ValueError("Invalid softcore_use_max_potential logical value")
    values = (_indexed(sections["softcore"], nqat, nstates, _real)
              if "softcore" in sections else None)
    return Softcore(values, mode in ("on", "ON", "1"))


def read_fep_parameters(path):
    """Standalone lookup-only reader; returns the four Fep-compatible fields.

    This allows lookup validation on full FEP files without changing q_fep.py.
    Other sections (bonded changes, exclusions, charges, etc.) are NOT processed.
    Numeric offsets are supported; residue/name offsets need a full FEP parser.
    """
    sections = _sections(path)
    rows = sections.get("fep", [])
    nstates = int(_key(rows, "states", "1"))
    if not 1 <= nstates <= 10:
        raise ValueError("Q supports 1..10 states")
    if any(w[0] in ("offset_name", "offset_residue") for w in rows):
        raise ValueError("Resolve residue offsets with the main FEP parser")
    offset = int(_key(rows, "offset", "0"))
    atoms = _indexed(sections.get("atoms", []), len(sections.get("atoms", [])), 1, int)
    atoms = {i: a[0]+offset for i, a in atoms.items()}
    types = {}
    for w in sections.get("atom_types", []):
        if len(w) < 8 or w[0] in types:
            raise ValueError("Invalid or duplicate FEP atom type")
        types[w[0]] = tuple(_real(v) for v in w[1:8])
    atom_types = (_indexed(sections["change_atoms"], len(atoms), nstates, str)
                  if sections.get("change_atoms") else {})
    if any(t not in types for row in atom_types.values() for t in row):
        raise ValueError("Undefined Q atom type")
    return FepParameters(nstates, atoms, types, atom_types)


@dataclass
class Lookup:
    values: list                 # [iq-1][lookup-column-1][state], binary64
    natyps: int
    nstates: int

    def _entry(self, iq, column, state):
        if not isinstance(iq, int) or not 1 <= iq <= len(self.values):
            raise IndexError("Q atom index must be 1..nqat")
        if not isinstance(state, int) or not 0 <= state < self.nstates:
            raise IndexError("State is zero-based")
        return self.values[iq-1][column-1][state]

    def alpha(self, iq, partner, state, *, q_partner=False):
        """Alpha for Q iq and ordinary TYPE partner, or Q jq if q_partner=True.

        Atom/type indices are one-based, state is zero-based (like state_atom).
        Do not pass a topology atom number or a Q type number as the partner.
        """
        limit = len(self.values) if q_partner else self.natyps
        if not isinstance(partner, int) or not 1 <= partner <= limit:
            raise IndexError("Partner index outside lookup")
        return self._entry(iq, self.natyps+partner if q_partner else partner, state)

    def qq_list_alpha(self, iq, jq, state):
        """Literal md.f90 nbqq indexing, including its jq=0 -> natyps quirk."""
        if not isinstance(jq, int) or not 0 <= jq <= len(self.values):
            raise IndexError("Q-Q list jq must be 0..nqat")
        return self._entry(iq, self.natyps+jq, state)


def _sqrt(x):
    # Production Q does not reject invalid radicands; retain IEEE NaN diagnostics.
    return math.sqrt(x) if x >= 0 else math.nan


def _six(x):
    # gfortran integer-power expansion under the production no-fast-math flags.
    x3 = (x*x)*x
    return x3*x3


def _converted(aq, bq, aj, bj, maximum, rule, qq):
    if rule == 1:
        return (-bq*bj + _sqrt(bq*bq*bj*bj + 4*maximum*aq*aj))/(2*maximum)
    if qq:
        return ((-2*_sqrt(bq*bj) + 2*_sqrt(bq*bj + maximum*_sqrt(bq*bj)))
                * _six(aq+aj)/(2*maximum))
    return ((-2*_sqrt(bq)*bj + 2*_sqrt(bq*(bj*bj) + maximum*_sqrt(bq)*bj))
            * _six(aq+aj)/(2*maximum))


def build_lookup(top, fep, softcore):
    """Construct from RAW q_topology.Topology and Fep-compatible parsed fields.

    top.bvdw must still contain raw epsilons (rule 2); fep.types contains raw
    Q epsilons. Do not preprocess/round either to F32. No input is mutated.
    Finite negative inputs are retained to reproduce Q's unchecked edge cases;
    a returned negative/NaN/Inf alpha must not be supplied to Bend's kernels.
    """
    nq, ns, nt = len(fep.atoms), fep.nstates, len(top.avdw[0])
    if top.rule not in (1, 2) or not 1 <= ns <= 10 or nt < 1:
        raise ValueError("Invalid combination rule, state count or atom-type count")
    if sorted(fep.atoms) != list(range(1, nq+1)):
        raise ValueError("Q atoms must be numbered 1..nqat")
    table = Lookup([[[0.0]*ns for _ in range(nt+nq)] for _ in range(nq)], nt, ns)
    if softcore.values is None:
        return table
    if not fep.atom_types or not fep.types:
        raise ValueError("[softcore] requires redefined Q types in [change_atoms]")
    if set(softcore.values) != set(fep.atoms) or set(fep.atom_types) != set(fep.atoms):
        raise ValueError("Softcore and type assignments must cover every Q atom")
    if len(top.bvdw[0]) != nt:
        raise ValueError("Inconsistent topology LJ arrays")
    ordinary = list(zip(top.avdw[0], top.bvdw[0]))
    qtypes = []
    maxima = []
    for i in range(1, nq+1):
        if len(fep.atom_types[i]) != ns or len(softcore.values[i]) != ns:
            raise ValueError("Wrong number of states")
        try:
            qtypes.append([tuple(fep.types[t][:2]) for t in fep.atom_types[i]])
        except KeyError as exc:
            raise ValueError("Undefined Q atom type") from exc
        if any(len(p) != 2 for p in qtypes[-1]):
            raise ValueError("Missing normal LJ fields")
        maxima.append(list(softcore.values[i]))
    inputs = [v for p in ordinary for v in p]
    inputs += [v for row in qtypes for p in row for v in p]
    inputs += [v for row in maxima for v in row]
    if not all(math.isfinite(v) for v in inputs):
        raise ValueError("Nonfinite lookup input")
    if top.rule == 2:
        ordinary = [(a, math.sqrt(abs(b))) for a, b in ordinary]
    for i in range(nq):
        for s in range(ns):
            aq, bq = qtypes[i][s]
            m = maxima[i][s]
            for j, (aj, bj) in enumerate(ordinary):
                table.values[i][j][s] = (0.0 if m == 0 else
                    _converted(aq, bq, aj, bj, m, top.rule, False)) if softcore.max_potential else m
            for j in range(nq):
                other = maxima[j][s]
                if m > QQ_THRESHOLD or other > QQ_THRESHOLD:
                    selected = (max(m, other) if m == 0 or other == 0 else min(m, other)) \
                        if softcore.max_potential else max(m, other)
                    aj, bj = qtypes[j][s]
                    table.values[i][nt+j][s] = (_converted(aq, bq, aj, bj, selected, top.rule, True)
                                               if softcore.max_potential else selected)
    return table
