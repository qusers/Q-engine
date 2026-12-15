"""Pure-Python Q `.inp` text parsing, editing, and value validation helpers."""

from __future__ import annotations

import math
import re
from typing import Any

from .errors import InputError

_COMMENT = re.compile(r"!|(?<!\S)[#*]")
_SECTION = re.compile(r"^\s*\[\s*([^\]]+?)\s*\]")


def _sections(lines: list[str]) -> list[tuple[str, int, int]]:
    """[(name_lower, header_index, end_index)]: end is the next header or len(lines)."""
    heads = [
        (i, m.group(1).strip().lower())
        for i, line in enumerate(lines)
        if (m := _SECTION.match(line))
    ]
    out: list[tuple[str, int, int]] = []
    for k, (i, name) in enumerate(heads):
        end = heads[k + 1][0] if k + 1 < len(heads) else len(lines)
        out.append((name, i, end))
    return out


def _key(line: str) -> str | None:
    words = line.split()
    if not words or words[0].startswith(("!", "#", "*")):
        return None
    return words[0].lower()


def _find(lines: list[str], section: str) -> tuple[int, int] | None:
    target = section.lower()
    for name, i, end in _sections(lines):
        if name == target:
            return i, end
    return None


def has_section(text: str, section: str) -> bool:
    """Return True if `[section]` (case-insensitive) exists in `text`."""
    return _find(text.splitlines(), section) is not None


def get(text: str, section: str, key: str) -> str | None:
    """Return the value of `key` in `section` (rest of its line), or None."""
    lines = text.splitlines()
    found = _find(lines, section)
    if found is None:
        return None
    i, end = found
    target = key.lower()
    for line in lines[i + 1 : end]:
        if _key(line) == target:
            words = _COMMENT.split(line, maxsplit=1)[0].split(None, 1)
            return words[1].strip() if len(words) > 1 else ""
    return None


def get_any(text: str, sections: tuple[str, ...], keys: tuple[str, ...]) -> str | None:
    """Return the first matching key across any candidate section/key alias."""
    for sec in sections:
        for key in keys:
            val = get(text, sec, key)
            if val is not None:
                return val
    return None


def section_lines(text: str, section: str) -> list[str] | None:
    """Return non-empty, non-comment lines of `section`, or None if absent."""
    lines = text.splitlines()
    found = _find(lines, section)
    if found is None:
        return None
    i, end = found
    return [
        _COMMENT.split(line, maxsplit=1)[0].rstrip()
        for line in lines[i + 1 : end]
        if _key(line) is not None
    ]


def set_key(text: str, section: str, key: str, value: str | None) -> str:
    """Set `key value` in `section` (added if absent); `value=None` removes the key."""
    lines = text.splitlines()
    found = _find(lines, section)
    if found is None:
        if value is None:
            return text
        body = "\n".join(lines).rstrip("\n")
        prefix = f"{body}\n\n" if body else ""
        return f"{prefix}[{section}]\n{key:<25} {value}\n"
    i, end = found
    target = key.lower()
    for k in range(i + 1, end):
        if _key(lines[k]) == target:
            if value is None:
                del lines[k]
            else:
                lines[k] = f"{key:<25} {value}"
            return "\n".join(lines) + "\n"
    if value is None:
        return text
    last = i
    for k in range(i + 1, end):
        if lines[k].strip():
            last = k
    lines.insert(last + 1, f"{key:<25} {value}")
    return "\n".join(lines) + "\n"


def set_section(text: str, section: str, body_lines: list[str]) -> str:
    """Replace the body of `section` (added if absent) with `body_lines`."""
    lines = text.splitlines()
    found = _find(lines, section)
    if found is None:
        body = "\n".join(lines).rstrip("\n")
        prefix = f"{body}\n\n" if body else ""
        return f"{prefix}[{section}]\n" + "".join(f"{b}\n" for b in body_lines)
    i, end = found
    tail = lines[end:]
    new = lines[: i + 1] + list(body_lines) + ([""] if tail else []) + tail
    return "\n".join(new) + "\n"


def remove_section(text: str, section: str) -> str:
    """Remove `[section]` and its body if present."""
    lines = text.splitlines()
    found = _find(lines, section)
    if found is None:
        return text
    i, end = found
    before = lines[:i]
    while before and not before[-1].strip():
        before.pop()
    after = lines[end:]
    new = before + ([""] if before and after else []) + after
    return ("\n".join(new) + "\n") if new else ""


def is_bool(value: Any) -> bool:
    return isinstance(value, bool) or (
        type(value).__module__ == "numpy" and type(value).__name__ in ("bool", "bool_")
    )


def integer(value: Any) -> str:
    """Represent a setting as a Q 32-bit integer, never truncating or wrapping it."""
    if is_bool(value):
        raise InputError(f"expected a 32-bit integer, got {value!r}")
    try:
        n = int(value)
        if -(2**31) <= n < 2**31 and (isinstance(value, str) or n == value):
            return str(n)
    except (TypeError, ValueError, OverflowError):
        pass
    raise InputError(f"expected a 32-bit integer, got {value!r}")


def parse_fortran_float(value: Any) -> float:
    if is_bool(value):
        raise InputError(f"expected a finite number, got {value!r}")
    if isinstance(value, str):
        token = value.strip().split()[0].replace("D", "E").replace("d", "e")
        val = float(token)
    else:
        val = float(value)
    if not math.isfinite(val):
        raise InputError(f"expected a finite number, got {value!r}")
    return val


def real(x: Any) -> str:
    """A finite real for a Q input: Python's shortest round-trip form."""
    if is_bool(x):
        raise InputError(f"expected a finite number, got {x!r}")
    try:
        value = parse_fortran_float(x)
        return repr(value)
    except (TypeError, ValueError, OverflowError, IndexError):
        pass
    raise InputError(f"expected a finite number, got {x!r}")


def real_vector(values: Any, name: str) -> tuple[float, ...]:
    """A sequence of finite reals, not a string or the characters in one."""
    try:
        if isinstance(values, (str, bytes)):
            raise TypeError
        out: list[float] = []
        for v in values:
            if is_bool(v):
                raise TypeError
            f = float(v)
            if not math.isfinite(f):
                raise ValueError
            out.append(f)
        return tuple(out)
    except (TypeError, ValueError, OverflowError):
        pass
    raise InputError(f"{name} must be a sequence of finite numbers")


def onoff(b: Any) -> str:
    if isinstance(b, str):
        b = b.strip().lower()
    if b in (True, "on", "yes", "true", "1"):
        return "on"
    if b in (False, "off", "no", "false", "0"):
        return "off"
    raise InputError(f"expected a boolean switch, got {b!r}")


def parse_bool(raw: str) -> bool:
    token = raw.strip().split()[0].lower()
    return onoff(token) == "on"


def mask_rows(mask: Any) -> list[str]:
    """Normalize a trajectory selection without Q's silent truncation."""
    if mask is None:
        return []
    rows = mask.splitlines() if isinstance(mask, str) else mask
    try:
        rows_iter = iter(rows)
    except TypeError as exc:
        raise InputError("trajectory_atoms needs a string or a sequence of lines") from exc
    lines: list[str] = []
    for row in rows_iter:
        if not isinstance(row, str) or len(row.splitlines()) > 1:
            raise InputError("trajectory_atoms needs a string or a sequence of lines")
        row = _COMMENT.split(row, maxsplit=1)[0].strip()
        if not row:
            continue
        if row.startswith(("[", "{")) or len(row) > 80:
            raise InputError("invalid trajectory_atoms line (maximum 80 characters)")
        lines.append(row)
    if len(lines) > 20:
        raise InputError("trajectory_atoms exceeds Q's 20-row limit")
    return lines


def has_dev_keys_in_text(text: str) -> bool:
    if not text:
        return False
    rules = (
        get(text, "MD", "constraint_rules")
        or get(text, "MD", "constraint-rules")
        or ""
    ).strip().lower()
    if rules == "dev":
        return True
    return any(
        get(text, "MD", k) is not None
        for k in (
            "constrain_solvent",
            "constrain-solvent",
            "constrain_solute",
            "constrain-solute",
            "constrain_hydrogens",
            "constrain-hydrogens",
            "constraint_algorithm",
            "constraint-algorithm",
        )
    )


def parse_inp_pure(text: str) -> dict[str, Any]:
    """Pure-Python fallback Q `.inp` parser when no native backend parser is available."""
    dev = has_dev_keys_in_text(text)

    def _int(sections: tuple[str, ...], keys: tuple[str, ...], default: int) -> int:
        raw = get_any(text, sections, keys)
        if raw is None or not raw.strip():
            return default
        return int(integer(raw.strip().split()[0]))

    def _flt(
        sections: tuple[str, ...], keys: tuple[str, ...], default: float | None
    ) -> float | None:
        raw = get_any(text, sections, keys)
        if raw is None or not raw.strip():
            return default
        return parse_fortran_float(raw)

    def _bl(sections: tuple[str, ...], keys: tuple[str, ...], default: bool) -> bool:
        raw = get_any(text, sections, keys)
        if raw is None or not raw.strip():
            return default
        return parse_bool(raw)

    def _str(sections: tuple[str, ...], keys: tuple[str, ...], default: str) -> str:
        raw = get_any(text, sections, keys)
        if raw is None or not raw.strip():
            return default
        return raw.strip().split()[0]

    alg_raw = get_any(text, ("MD",), ("constraint_algorithm", "constraint-algorithm"))
    if alg_raw:
        parts = alg_raw.strip().lower().split()
        if len(parts) != 2:
            raise InputError(f"constraint_algorithm expects 2 tokens, got {alg_raw!r}")
        solute_alg, solvent_alg = parts[0], parts[1]
    elif dev:
        solute_alg, solvent_alg = "lincs", "settle"
    else:
        solute_alg, solvent_alg = "shake", "shake"

    polarisation = _bl(("solvent", "water"), ("polarization", "polarisation"), True)
    charge_corr = _bl(
        ("solvent", "water"), ("charge_correction", "charge-correction"), polarisation
    )

    fep_file = _str(("files",), ("fep",), "")
    lam_lines = section_lines(text, "lambdas")
    lambdas: list[float] = []
    if lam_lines:
        for ln in lam_lines:
            for tok in ln.split():
                lambdas.append(parse_fortran_float(tok))
    elif fep_file:
        lambdas = [1.0]

    flam_lines = section_lines(text, "foreign_lambdas") or section_lines(
        text, "foreign-lambdas"
    )
    foreign_lambdas: list[float] = []
    if flam_lines:
        for ln in flam_lines:
            for tok in ln.split():
                foreign_lambdas.append(parse_fortran_float(tok))

    frest_lines = section_lines(text, "foreign_rest") or section_lines(
        text, "foreign-rest"
    )
    foreign_rest: list[float] = []
    if frest_lines:
        for ln in frest_lines:
            for tok in ln.split():
                foreign_rest.append(parse_fortran_float(tok))

    mask = section_lines(text, "trajectory_atoms")
    if mask is None:
        mask = section_lines(text, "trajectory-atoms")
    traj_atoms = "\n".join(mask_rows(mask)) if mask is not None else ""

    def _parse_restraints(
        sec: str, kind: str
    ) -> list[tuple[Any, ...]]:
        raw_lines = section_lines(text, sec) or section_lines(
            text, sec.replace("_", "-")
        )
        if not raw_lines:
            return []
        rows: list[tuple[Any, ...]] = []
        for ln in raw_lines:
            toks = ln.split()
            if kind == "seq":
                if len(toks) < 3:
                    raise InputError(f"invalid sequence_restraints row: {ln!r}")
                ai, aj = int(toks[0]), int(toks[1])
                k = parse_fortran_float(toks[2])
                ih = bool(int(toks[3])) if len(toks) > 3 else False
                to_center = int(toks[4]) if len(toks) > 4 else 0
                rows.append((ai, aj, k, ih, to_center))
            elif kind == "dist":
                if ":" in ln:
                    continue
                if len(toks) < 5:
                    raise InputError(f"invalid distance_restraints row: {ln!r}")
                ai, aj = int(toks[0]), int(toks[1])
                d1, d2, k = (
                    parse_fortran_float(toks[2]),
                    parse_fortran_float(toks[3]),
                    parse_fortran_float(toks[4]),
                )
                ipsi = int(toks[5]) if len(toks) > 5 else 0
                rows.append((ai, aj, d1, d2, k, ipsi))
            elif kind == "ang":
                if len(toks) < 6:
                    raise InputError(f"invalid angle_restraints row: {ln!r}")
                ai, aj, ak = int(toks[0]), int(toks[1]), int(toks[2])
                ang = parse_fortran_float(toks[3])
                k = parse_fortran_float(toks[4])
                ipsi = int(toks[5])
                rows.append((ai, aj, ak, ipsi, ang, k))
            elif kind == "wall":
                if len(toks) < 6:
                    raise InputError(f"invalid wall_restraints row: {ln!r}")
                ai, aj = int(toks[0]), int(toks[1])
                d, k, am, dm = (
                    parse_fortran_float(toks[2]),
                    parse_fortran_float(toks[3]),
                    parse_fortran_float(toks[4]),
                    parse_fortran_float(toks[5]),
                )
                ih = bool(int(toks[6])) if len(toks) > 6 else False
                rows.append((ai, aj, d, k, am, dm, ih))
            elif kind == "pos":
                if len(toks) < 8:
                    raise InputError(f"invalid atom_restraints row: {ln!r}")
                a = int(toks[0])
                x = (
                    parse_fortran_float(toks[1]),
                    parse_fortran_float(toks[2]),
                    parse_fortran_float(toks[3]),
                )
                k_vec = (
                    parse_fortran_float(toks[4]),
                    parse_fortran_float(toks[5]),
                    parse_fortran_float(toks[6]),
                )
                ipsi = int(toks[7])
                rows.append((a, ipsi, x, k_vec))
        return rows

    lrf_val = _bl(("MD",), ("lrf",), True)
    lrf_cut = _flt(("cut-offs", "cut_offs"), ("lrf",), 99.0)

    return {
        "topology": _str(("files",), ("topology",), ""),
        "fep": fep_file,
        "restart": _str(("files",), ("restart",), ""),
        "energy_file": _str(("files",), ("energy",), ""),
        "trajectory_file": _str(("files",), ("trajectory",), ""),
        "final_file": _str(("files",), ("final",), ""),
        "seed": _int(("MD",), ("random_seed", "random-seed"), 0),
        "initial_temperature": _flt(
            ("MD",), ("initial_temperature", "initial-temperature"), None
        ),
        "shell_radius": _flt(("sphere",), ("shell_radius", "shell-radius"), 0.85),
        "exclude_bonded": _bl(("sphere",), ("exclude_bonded", "exclude-bonded"), False),
        "solute_solute": _flt(
            ("cut-offs", "cut_offs"), ("solute_solute", "solute-solute"), 10.0
        ),
        "solvent_solvent": _flt(
            ("cut-offs", "cut_offs"), ("solvent_solvent", "solvent-solvent"), 10.0
        ),
        "solute_solvent": _flt(
            ("cut-offs", "cut_offs"), ("solute_solvent", "solute-solvent"), 10.0
        ),
        "q_atom": _flt(("cut-offs", "cut_offs"), ("q_atom", "q-atom"), 99.0),
        "lrf": lrf_val,
        "lrf_cutoff": lrf_cut,
        "radial_force": _flt(("solvent", "water"), ("radial_force", "radial-force"), -1.0),
        "polarisation": polarisation,
        "polarisation_force": _flt(
            ("solvent", "water"),
            (
                "polarization_force",
                "polarisation_force",
                "polarization-force",
                "polarisation-force",
            ),
            -1.0,
        ),
        "charge_correction": charge_corr,
        "non_bond": _int(("intervals",), ("non_bond", "non-bond"), 30),
        "hmr": _bl(("MD",), ("hmr",), False),
        "hmr_target_mass": _flt(("MD",), ("hmr_target_mass", "hmr-target-mass"), 3.024),
        "solute_constraint_algorithm": solute_alg,
        "solvent_constraint_algorithm": solvent_alg,
        "steps": _int(("MD",), ("steps",), 0),
        "stepsize": _flt(("MD",), ("stepsize",), 1.0),
        "temperature": _flt(("MD",), ("temperature",), 300.0),
        "thermostat": _str(("MD",), ("thermostat",), "berendsen").lower(),
        "bath_coupling": _flt(("MD",), ("bath_coupling", "bath-coupling"), 10.0),
        "langevin_friction": _flt(
            ("MD",), ("langevin_friction", "langevin-friction"), 1.0
        ),
        "langevin_seed": _int(("MD",), ("langevin_seed", "langevin-seed"), 0),
        "constrain_solvent": _bl(
            ("MD",),
            ("constrain_solvent", "constrain-solvent", "shake_solvent", "shake-solvent"),
            True,
        ),
        "constrain_solute": _bl(
            ("MD",),
            ("constrain_solute", "constrain-solute", "shake_solute", "shake-solute"),
            False,
        ),
        "constrain_hydrogens": _bl(
            ("MD",),
            (
                "constrain_hydrogens",
                "constrain-hydrogens",
                "shake_hydrogens",
                "shake-hydrogens",
            ),
            True,
        ),
        "separate_scaling": _bl(
            ("MD",), ("separate_scaling", "separate-scaling"), False
        ),
        "shell_force": _flt(("sphere",), ("shell_force", "shell-force"), 10.0),
        "lambdas": tuple(lambdas),
        "foreign_lambdas": tuple(foreign_lambdas),
        "rest_scale": _flt(("MD",), ("rest_scale", "rest-scale"), 1.0),
        "foreign_rest": tuple(foreign_rest),
        "seq_restraints": _parse_restraints("sequence_restraints", "seq"),
        "dist_restraints": _parse_restraints("distance_restraints", "dist"),
        "ang_restraints": _parse_restraints("angle_restraints", "ang"),
        "wall_restraints": _parse_restraints("wall_restraints", "wall"),
        "pos_restraints": _parse_restraints("atom_restraints", "pos"),
        "output": _int(("intervals",), ("output",), 100),
        "energy": _int(("intervals",), ("energy",), 0),
        "trajectory": _int(("intervals",), ("trajectory",), 0),
        "trajectory_atoms": traj_atoms,
    }
