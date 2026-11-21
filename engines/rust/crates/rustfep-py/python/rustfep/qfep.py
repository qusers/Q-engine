"""qfep from energies in memory (the report of `rustfep qfep < input`)."""

from collections.abc import Mapping
import os
from pathlib import Path

from . import _native
from .energy import RunResult


class QfepError(RuntimeError):
    """qfep stopped (as `rustfep qfep` terminates abnormally); .output has its report so far."""

    def __init__(self, message, output):
        super().__init__(message)
        self.output = output


def qfep(inp, energies: Mapping[str, object] | None = None, workdir=None) -> str:
    """Run qfep and return its standard output (banner and report).

    inp:      the qfep input (its text, or a path to it).
    energies: energy files by the names the input lists, each a RunResult, bytes, or a
              path; names not given are read from workdir (default: the current folder).
    The text equals `rustfep qfep < input` byte for byte.
    """
    if isinstance(inp, os.PathLike) or (isinstance(inp, str) and "\n" not in inp):
        inp = Path(inp).read_text()
    files = {}
    for name, e in (energies or {}).items():
        if isinstance(e, RunResult):
            files[name] = e.energy_file_bytes()
        elif isinstance(e, (bytes, bytearray)):
            files[name] = bytes(e)
        else:
            files[name] = Path(e).read_bytes()
    out, error = _native.qfep(inp, files, str(workdir or Path.cwd()))
    if error is not None:
        raise QfepError(error, out)
    return out
