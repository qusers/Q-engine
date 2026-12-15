"""Engine-agnostic restraint dataclasses (1-based atom indices, matching Q `.inp`)."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import groupby
from numbers import Integral
from typing import Any

from . import _inp
from .errors import InputError


@dataclass(frozen=True)
class Coord:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "x", float(_inp.real(self.x)))
        object.__setattr__(self, "y", float(_inp.real(self.y)))
        object.__setattr__(self, "z", float(_inp.real(self.z)))


def _coord(value: Any) -> Coord:
    if isinstance(value, Coord):
        return value
    if hasattr(value, "x") and hasattr(value, "y") and hasattr(value, "z"):
        return Coord(value.x, value.y, value.z)
    try:
        if isinstance(value, (str, bytes)):
            raise TypeError
        x, y, z = value
    except (TypeError, ValueError):
        raise InputError(
            "position restraint x and k each need exactly 3 numbers"
        ) from None
    return Coord(x, y, z)


def _indices(*atoms: Any, ipsi: Any = 0) -> None:
    if any(not isinstance(a, Integral) or _inp.is_bool(a) or a < 1 for a in atoms):
        raise InputError("restraint atom indices must be integers >= 1")
    if not isinstance(ipsi, Integral) or _inp.is_bool(ipsi) or ipsi < 0:
        raise InputError("restraint ipsi must be an integer >= 0")


def _flag_01(value: Any, field_name: str = "ih") -> bool:
    if _inp.is_bool(value):
        return bool(value)
    if isinstance(value, Integral) and value in (0, 1):
        return bool(value)
    raise InputError(
        f"restraint {field_name} must be a bool or 0/1 integer, got {value!r}"
    )


def _line(kind: str, atoms: tuple[int, ...], values: tuple[float, ...], *flags: Any) -> str:
    """Format a Q restraint record fitting Q's 80-character line limit."""
    prefix = " ".join(str(int(i)) for i in atoms)
    suffix = " ".join(str(int(i)) for i in flags)
    fields = [_inp.real(v) for v in values]
    line = f"{prefix} {' '.join(fields)} {suffix}"
    if len(line) <= 80:
        return line

    compact: list[str] = []
    for fld, group in groupby(fields):
        count = len(list(group))
        mantissa, _, exponent = fld.partition("e")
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

    def __post_init__(self) -> None:
        _indices(self.ai, self.aj)
        object.__setattr__(self, "ai", int(self.ai))
        object.__setattr__(self, "aj", int(self.aj))
        object.__setattr__(self, "k", float(_inp.real(self.k)))
        object.__setattr__(self, "ih", _flag_01(self.ih, "ih"))
        object.__setattr__(self, "to_center", int(_inp.integer(self.to_center)))

    def _inp_line(self) -> str:
        return _line("sequence", (self.ai, self.aj), (self.k,), bool(self.ih), self.to_center)


@dataclass(frozen=True)
class PosRestraint:
    a: int
    ipsi: int
    x: Coord
    k: Coord

    def __post_init__(self) -> None:
        _indices(self.a, ipsi=self.ipsi)
        object.__setattr__(self, "a", int(self.a))
        object.__setattr__(self, "ipsi", int(self.ipsi))
        object.__setattr__(self, "x", _coord(self.x))
        object.__setattr__(self, "k", _coord(self.k))

    def _inp_line(self) -> str:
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

    def __post_init__(self) -> None:
        _indices(self.ai, self.aj, ipsi=self.ipsi)
        object.__setattr__(self, "ai", int(self.ai))
        object.__setattr__(self, "aj", int(self.aj))
        object.__setattr__(self, "d1", float(_inp.real(self.d1)))
        object.__setattr__(self, "d2", float(_inp.real(self.d2)))
        object.__setattr__(self, "k", float(_inp.real(self.k)))
        object.__setattr__(self, "ipsi", int(self.ipsi))

    def _inp_line(self) -> str:
        return _line("distance", (self.ai, self.aj), (self.d1, self.d2, self.k), self.ipsi)


@dataclass(frozen=True)
class AngRestraint:
    ai: int
    aj: int
    ak: int
    ipsi: int
    ang: float
    k: float

    def __post_init__(self) -> None:
        _indices(self.ai, self.aj, self.ak, ipsi=self.ipsi)
        object.__setattr__(self, "ai", int(self.ai))
        object.__setattr__(self, "aj", int(self.aj))
        object.__setattr__(self, "ak", int(self.ak))
        object.__setattr__(self, "ipsi", int(self.ipsi))
        object.__setattr__(self, "ang", float(_inp.real(self.ang)))
        object.__setattr__(self, "k", float(_inp.real(self.k)))

    def _inp_line(self) -> str:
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

    def __post_init__(self) -> None:
        _indices(self.ai, self.aj)
        object.__setattr__(self, "ai", int(self.ai))
        object.__setattr__(self, "aj", int(self.aj))
        object.__setattr__(self, "d", float(_inp.real(self.d)))
        object.__setattr__(self, "k", float(_inp.real(self.k)))
        object.__setattr__(self, "a_morse", float(_inp.real(self.a_morse)))
        object.__setattr__(self, "d_morse", float(_inp.real(self.d_morse)))
        object.__setattr__(self, "ih", _flag_01(self.ih, "ih"))

    def _inp_line(self) -> str:
        values = (self.d, self.k, self.a_morse, self.d_morse)
        return _line("wall", (self.ai, self.aj), values, bool(self.ih))


RESTRAINT_SECTIONS: dict[str, tuple[str, type[Any]]] = {
    "seq_restraints": ("sequence_restraints", SeqRestraint),
    "dist_restraints": ("distance_restraints", DistRestraint),
    "ang_restraints": ("angle_restraints", AngRestraint),
    "wall_restraints": ("wall_restraints", WallRestraint),
    "pos_restraints": ("atom_restraints", PosRestraint),
}


def coerce_restraint(name: str, item: Any) -> Any:
    """Coerce a `q_engine` or duck-typed native (`rustfep`/`qgpu`) restraint into `q_engine`."""
    _, cls = RESTRAINT_SECTIONS[name]
    if isinstance(item, cls):
        return item
    cls_name = type(item).__name__
    if cls_name == cls.__name__:
        if cls is SeqRestraint:
            return SeqRestraint(item.ai, item.aj, item.k, item.ih, item.to_center)
        if cls is PosRestraint:
            return PosRestraint(item.a, item.ipsi, item.x, item.k)
        if cls is DistRestraint:
            return DistRestraint(item.ai, item.aj, item.d1, item.d2, item.k, item.ipsi)
        if cls is AngRestraint:
            return AngRestraint(item.ai, item.aj, item.ak, item.ipsi, item.ang, item.k)
        if cls is WallRestraint:
            return WallRestraint(
                item.ai, item.aj, item.d, item.k, item.a_morse, item.d_morse, item.ih
            )
    raise TypeError(f"{name} must contain q_engine.{cls.__name__}, got {cls_name}")


def validate_restraints(name: str, items: Iterable[Any]) -> tuple[Any, ...]:
    """Validate and freeze a sequence of restraints of the type for `name`."""
    return tuple(coerce_restraint(name, r) for r in items)


__all__ = [
    "RESTRAINT_SECTIONS",
    "AngRestraint",
    "Coord",
    "DistRestraint",
    "PosRestraint",
    "SeqRestraint",
    "WallRestraint",
    "coerce_restraint",
    "validate_restraints",
]
