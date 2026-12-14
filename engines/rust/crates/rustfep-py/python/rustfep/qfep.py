"""qfep from energies in memory (the report of `rustfep qfep < input`)."""

from collections.abc import Mapping
import os
from pathlib import Path

from . import _native
from .energy import RunResult
from .errors import QgpuError


class QfepError(QgpuError):
    """qfep stopped (as `rustfep qfep` terminates abnormally); .output has its report so far."""

    def __init__(self, message, output):
        super().__init__(message)
        self.output = output


def qfep(inp, energies: Mapping[str, object] | None = None, workdir=None,
         energies_csv=True) -> str:
    """Run qfep and return its standard output (banner and report).

    inp:      the qfep input (its text, or a path to it).
    energies: energy files by the names the input lists, each a RunResult, bytes, or a
              path; names not given are read from workdir (default: the current folder).
              REST2 runs are unsupported. Q record bytes cannot identify their scales.
    energies_csv: True (the command's default): Q dev's qfep, which writes energies.csv
              into workdir as `rustfep qfep` does in its folder; a path: write it there;
              False: Q main's qfep and no energies.csv (`rustfep qfep --no-energies-csv`).
    The text equals `rustfep qfep [--no-energies-csv] < input` byte for byte.
    """
    if isinstance(inp, os.PathLike) or (isinstance(inp, str) and "\n" not in inp):
        inp = Path(inp).read_text()
    files = {}
    for name, e in (energies or {}).items():
        if isinstance(e, RunResult):
            if e.has_rest:
                raise QfepError(f"{name}: qfep cannot reconstruct REST2 Hamiltonians", "")
            files[name] = e.energy_file_bytes()
        elif isinstance(e, (bytes, bytearray)):
            files[name] = bytes(e)
        else:
            files[name] = Path(e).read_bytes()
    folder = Path(workdir or Path.cwd())
    out, csv, error = _native.qfep(inp, files, str(folder), bool(energies_csv))
    if csv is not None:
        target = folder / "energies.csv" if energies_csv is True else folder / Path(energies_csv)
        target.write_text(csv)
    if error is not None:
        raise QfepError(error, out)
    return out
