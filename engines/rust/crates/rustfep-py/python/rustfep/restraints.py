"""Restraint types matching QGPU's `qgpu.restraints`.

Atom indices are 1-based, exactly as in Q `.inp` files.
"""

from dataclasses import dataclass
from itertools import groupby
from numbers import Integral

from . import _inp
from .errors import InputError


@dataclass(frozen=True)
class Coord:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0

    def __post_init__(self):
        object.__setattr__(self, "x", float(_inp.real(self.x)))
        object.__setattr__(self, "y", float(_inp.real(self.y)))
        object.__setattr__(self, "z", float(_inp.real(self.z)))


def _coord(value):
    """Keep Coord defaults explicit; never pad a supplied sequence with zeros."""
    if isinstance(value, Coord):
        return value
    try:
        if isinstance(value, (str, bytes)):
            raise TypeError
        x, y, z = value
    except (TypeError, ValueError):
        raise InputError("position restraint x and k each need exactly 3 numbers") from None
    return Coord(x, y, z)


def _indices(*atoms, ipsi=0):
    if any(not isinstance(a, Integral) or _inp._is_bool(a) or a < 1 for a in atoms):
        raise InputError("restraint atom indices must be integers >= 1")
    if not isinstance(ipsi, Integral) or _inp._is_bool(ipsi) or ipsi < 0:
        raise InputError("restraint ipsi must be an integer >= 0")


def _flag_01(value, field_name="ih"):
    if _inp._is_bool(value):
        return bool(value)
    if isinstance(value, Integral) and value in (0, 1):
        return bool(value)
    raise InputError(f"restraint {field_name} must be a bool or 0/1 integer, got {value!r}")


def _line(kind, atoms, values, *flags):
    """Fit Q's character(80) record without rounding or clipping the last field."""
    prefix = " ".join(str(int(i)) for i in atoms)
    suffix = " ".join(str(int(i)) for i in flags)
    fields = [_inp.real(v) for v in values]
    line = f"{prefix} {' '.join(fields)} {suffix}"
    if len(line) <= 80:
        return line

    # Q's list-directed read accepts a repetition count (3*100.25) and a
    # signed exponent without E (1.25-5). Group strings to keep -0 distinct.
    compact = []
    for field, group in groupby(fields):
        count = len(list(group))
        mantissa, _, exponent = field.partition("e")
        token = mantissa.removesuffix(".0")
        if token.startswith(("0.", "-0.")):
            token = token.replace("0.", ".", 1)
        if exponent:
            token += f"{int(exponent):+d}"
        compact.append(f"{count}*{token}" if count > 1 else token)
    line = f"{prefix} {' '.join(compact)} {suffix}"
    if len(line) > 80:
        raise InputError(f"{kind} restraint exceeds Q's 80-character record limit")
    return line


@dataclass(frozen=True)
class SeqRestraint:
    ai: int
    aj: int
    k: float
    ih: bool = False
    to_center: int = 0

    def __post_init__(self):
        _indices(self.ai, self.aj)
        object.__setattr__(self, "k", float(_inp.real(self.k)))
        object.__setattr__(self, "ih", _flag_01(self.ih, "ih"))
        object.__setattr__(self, "to_center", int(_inp.integer(self.to_center)))

    def _inp_line(self):
        return _line("sequence", (self.ai, self.aj), (self.k,), bool(self.ih), self.to_center)


@dataclass(frozen=True)
class PosRestraint:
    a: int
    ipsi: int
    x: Coord
    k: Coord

    def __post_init__(self):
        _indices(self.a, ipsi=self.ipsi)
        object.__setattr__(self, "x", _coord(self.x))
        object.__setattr__(self, "k", _coord(self.k))

    def _inp_line(self):
        values = (self.x.x, self.x.y, self.x.z, self.k.x, self.k.y, self.k.z)
        return _line("atom", (self.a,), values, self.ipsi)


@dataclass(frozen=True)
class DistRestraint:
    ai: int
    aj: int
    d1: float
    d2: float
    k: float
    ipsi: int = 0

    def __post_init__(self):
        _indices(self.ai, self.aj, ipsi=self.ipsi)
        object.__setattr__(self, "d1", float(_inp.real(self.d1)))
        object.__setattr__(self, "d2", float(_inp.real(self.d2)))
        object.__setattr__(self, "k", float(_inp.real(self.k)))

    def _inp_line(self):
        return _line("distance", (self.ai, self.aj), (self.d1, self.d2, self.k), self.ipsi)


@dataclass(frozen=True)
class AngRestraint:
    ai: int
    aj: int
    ak: int
    ipsi: int
    ang: float
    k: float

    def __post_init__(self):
        _indices(self.ai, self.aj, self.ak, ipsi=self.ipsi)
        object.__setattr__(self, "ang", float(_inp.real(self.ang)))
        object.__setattr__(self, "k", float(_inp.real(self.k)))

    def _inp_line(self):
        return _line("angle", (self.ai, self.aj, self.ak), (self.ang, self.k), self.ipsi)


@dataclass(frozen=True)
class WallRestraint:
    ai: int
    aj: int
    d: float
    k: float
    a_morse: float
    d_morse: float
    ih: bool = False

    def __post_init__(self):
        _indices(self.ai, self.aj)
        object.__setattr__(self, "d", float(_inp.real(self.d)))
        object.__setattr__(self, "k", float(_inp.real(self.k)))
        object.__setattr__(self, "a_morse", float(_inp.real(self.a_morse)))
        object.__setattr__(self, "d_morse", float(_inp.real(self.d_morse)))
        object.__setattr__(self, "ih", _flag_01(self.ih, "ih"))

    def _inp_line(self):
        values = (self.d, self.k, self.a_morse, self.d_morse)
        return _line("wall", (self.ai, self.aj), values, bool(self.ih))


# Config/update_config field -> (.inp section name, restraint class)
RESTRAINT_SECTIONS = {
    "seq_restraints": ("sequence_restraints", SeqRestraint),
    "dist_restraints": ("distance_restraints", DistRestraint),
    "ang_restraints": ("angle_restraints", AngRestraint),
    "wall_restraints": ("wall_restraints", WallRestraint),
    "pos_restraints": ("atom_restraints", PosRestraint),
}


def validate_restraints(name, items):
    """Validate and freeze a sequence of restraints of the type for `name`."""
    _, cls = RESTRAINT_SECTIONS[name]
    out = tuple(items)
    for r in out:
        if not isinstance(r, cls):
            raise TypeError(f"{name} must contain rustfep.{cls.__name__}, got {type(r).__name__}")
    return out
