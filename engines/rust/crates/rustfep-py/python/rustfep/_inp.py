"""Editing a qdyn input file's text: `[section]` headers and `key value` lines.

The engine keeps its settings as qdyn input text, so that every run() is the
`rustfep qdyn` run of `Engine.input_text` (docs/python-api.md). Only the lines
a change touches are rewritten; everything else is kept as written.
"""

import math
import re

from .errors import InputError

_COMMENT = re.compile(r"!|(?<!\S)[#*]")

_SECTION = re.compile(r"^\s*\[\s*([^\]]+?)\s*\]")


def _sections(lines):
    """[(name_lower, header_index, end_index)]: end is the next header or len(lines)."""
    heads = [(i, m.group(1).lower()) for i, line in enumerate(lines)
             if (m := _SECTION.match(line))]
    out = []
    for k, (i, name) in enumerate(heads):
        end = heads[k + 1][0] if k + 1 < len(heads) else len(lines)
        out.append((name, i, end))
    return out


def _key(line):
    words = line.split()
    if not words or words[0].startswith(("!", "#", "*")):
        return None
    return words[0].lower()


def _find(lines, section):
    for name, i, end in _sections(lines):
        if name == section.lower():
            return i, end
    return None


def get(text, section, key):
    """The value of `key` in `section` (the rest of its line), or None."""
    lines = text.splitlines()
    found = _find(lines, section)
    if found is None:
        return None
    i, end = found
    for line in lines[i + 1:end]:
        if _key(line) == key.lower():
            words = _COMMENT.split(line, maxsplit=1)[0].split(None, 1)
            return words[1].strip() if len(words) > 1 else ""
    return None


def section_lines(text, section):
    """The non-empty, non-comment lines of `section`, or None if it is absent."""
    lines = text.splitlines()
    found = _find(lines, section)
    if found is None:
        return None
    i, end = found
    return [
        _COMMENT.split(line, maxsplit=1)[0].rstrip()
        for line in lines[i + 1:end] if _key(line) is not None
    ]


def set_key(text, section, key, value):
    """Sets `key value` in `section` (added if absent); value None removes the key."""
    lines = text.splitlines()
    found = _find(lines, section)
    if found is None:
        if value is None:
            return text
        body = "\n".join(lines).rstrip("\n")
        return f"{body}\n\n[{section}]\n{key:<25} {value}\n"
    i, end = found
    for k in range(i + 1, end):
        if _key(lines[k]) == key.lower():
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


def set_section(text, section, body_lines):
    """Replaces the body of `section` (added if absent) by `body_lines`."""
    lines = text.splitlines()
    found = _find(lines, section)
    if found is None:
        body = "\n".join(lines).rstrip("\n")
        return f"{body}\n\n[{section}]\n" + "".join(f"{b}\n" for b in body_lines)
    i, end = found
    tail = lines[end:]
    new = lines[:i + 1] + list(body_lines) + ([""] if tail else []) + tail
    return "\n".join(new) + "\n"


def remove_section(text, section):
    """Removes `[section]` and its body if present."""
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


def _is_bool(value):
    return isinstance(value, bool) or (
        type(value).__module__ == "numpy" and type(value).__name__ in ("bool", "bool_")
    )


def integer(value):
    """Represent a setting as a Q integer, never truncating or wrapping it."""
    if _is_bool(value):
        raise InputError(f"expected a 32-bit integer, got {value!r}")
    try:
        n = int(value)
        if -(2**31) <= n < 2**31 and (isinstance(value, str) or n == value):
            return str(n)
    except (TypeError, ValueError, OverflowError):
        pass
    raise InputError(f"expected a 32-bit integer, got {value!r}")


def real(x):
    """A finite real for a Q input: Python's shortest round-trip form."""
    if _is_bool(x):
        raise InputError(f"expected a finite number, got {x!r}")
    try:
        value = float(x)
        if math.isfinite(value):
            return repr(value)
    except (TypeError, ValueError, OverflowError):
        pass
    raise InputError(f"expected a finite number, got {x!r}")


def real_vector(values, name):
    """A sequence of finite reals, not a string or the characters in one."""
    try:
        if isinstance(values, (str, bytes)):
            raise TypeError
        out = []
        for v in values:
            if _is_bool(v):
                raise TypeError
            f = float(v)
            if not math.isfinite(f):
                raise ValueError
            out.append(f)
        return tuple(out)
    except (TypeError, ValueError, OverflowError):
        pass
    raise InputError(f"{name} must be a sequence of finite numbers")


def onoff(b):
    if isinstance(b, str):
        b = b.strip().lower()
    if b in (True, "on", "yes", "true", "1"):
        return "on"
    if b in (False, "off", "no", "false", "0"):
        return "off"
    raise InputError(f"expected a boolean switch, got {b!r}")


def mask_rows(mask):
    """Normalize a trajectory selection without Q's silent truncation."""
    if mask is None:
        return []
    rows = mask.splitlines() if isinstance(mask, str) else mask
    try:
        rows = iter(rows)
    except TypeError as exc:
        raise InputError("trajectory_atoms needs a string or a sequence of lines") from exc
    lines = []
    for row in rows:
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
