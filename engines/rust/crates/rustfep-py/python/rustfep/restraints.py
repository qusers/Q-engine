"""Restraint types matching QGPU's `qgpu.restraints`.

Atom indices are 1-based, exactly as in Q `.inp` files.
"""

from dataclasses import dataclass

from . import _inp


@dataclass(frozen=True)
class Coord:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0


def _coord(value):
    """Accept a Coord or any (x, y, z) sequence."""
    return value if isinstance(value, Coord) else Coord(*value)


@dataclass(frozen=True)
class SeqRestraint:
    ai: int
    aj: int
    k: float
    ih: bool = False
    to_center: int = 0

    def _inp_line(self):
        return f"{int(self.ai)} {int(self.aj)} {_inp.real(self.k)} {1 if self.ih else 0} {int(self.to_center)}"


@dataclass(frozen=True)
class PosRestraint:
    a: int
    ipsi: int
    x: Coord
    k: Coord

    def __post_init__(self):
        object.__setattr__(self, "x", _coord(self.x))
        object.__setattr__(self, "k", _coord(self.k))

    def _inp_line(self):
        return (
            f"{int(self.a)} "
            f"{_inp.real(self.x.x)} {_inp.real(self.x.y)} {_inp.real(self.x.z)} "
            f"{_inp.real(self.k.x)} {_inp.real(self.k.y)} {_inp.real(self.k.z)} "
            f"{int(self.ipsi)}"
        )


@dataclass(frozen=True)
class DistRestraint:
    ai: int
    aj: int
    d1: float
    d2: float
    k: float
    ipsi: int = 0

    def _inp_line(self):
        return (
            f"{int(self.ai)} {int(self.aj)} "
            f"{_inp.real(self.d1)} {_inp.real(self.d2)} {_inp.real(self.k)} {int(self.ipsi)}"
        )


@dataclass(frozen=True)
class AngRestraint:
    ai: int
    aj: int
    ak: int
    ipsi: int
    ang: float
    k: float

    def _inp_line(self):
        return (
            f"{int(self.ai)} {int(self.aj)} {int(self.ak)} "
            f"{_inp.real(self.ang)} {_inp.real(self.k)} {int(self.ipsi)}"
        )


@dataclass(frozen=True)
class WallRestraint:
    ai: int
    aj: int
    d: float
    k: float
    a_morse: float
    d_morse: float
    ih: bool = False

    def _inp_line(self):
        return (
            f"{int(self.ai)} {int(self.aj)} {_inp.real(self.d)} {_inp.real(self.k)} "
            f"{_inp.real(self.a_morse)} {_inp.real(self.d_morse)} {1 if self.ih else 0}"
        )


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
