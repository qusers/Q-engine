"""Engine-agnostic analysis helpers delegating to `rustfep` when installed."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ..errors import BackendUnavailableError, InputError, QfepError
from ..results import RunResult


def _require_rustfep() -> Any:
    try:
        import rustfep
    except ImportError as exc:
        raise BackendUnavailableError(
            "q_engine.analysis requires the 'q-engine-rust' (rustfep) package; "
            "install it with `pip install 'q-engine[rust]'`"
        ) from exc
    return rustfep


def qfep(
    inp: str | os.PathLike[str],
    energies: Mapping[str, object] | None = None,
    workdir: str | os.PathLike[str] | None = None,
    energies_csv: bool | str | os.PathLike[str] = True,
) -> str:
    """Run Q's `qfep` analysis and return its standard output report.

    `energies` maps energy filenames referenced in `inp` to `q_engine.RunResult`,
    `rustfep.RunResult`, raw `bytes`, or file paths.
    """
    rf = _require_rustfep()
    adapted: dict[str, object] | None = None
    if energies is not None:
        adapted = {}
        for name, item in energies.items():
            if isinstance(item, RunResult):
                if item.has_rest:
                    raise QfepError(
                        f"{name}: qfep cannot reconstruct REST2 Hamiltonians", ""
                    )
                if item._backend_result is not None and isinstance(
                    item._backend_result, rf.RunResult
                ):
                    adapted[name] = item._backend_result
                else:
                    adapted[name] = item.energy_file_bytes()
            elif isinstance(item, (bytes, bytearray)):
                adapted[name] = bytes(item)
            elif isinstance(item, rf.RunResult):
                adapted[name] = item
            else:
                adapted[name] = Path(item)  # type: ignore[arg-type]
    try:
        return str(
            rf.qfep(
                inp,
                energies=adapted,
                workdir=workdir,
                energies_csv=energies_csv,
            )
        )
    except rf.QfepError as exc:
        raise QfepError(str(exc), getattr(exc, "output", "")) from exc
    except (rf.InputError, ValueError) as exc:
        raise InputError(str(exc)) from exc


def foreign_bar(
    tables: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
    temperature: float = 298.0,
    skip: int | None = None,
    stride: int = 1,
) -> dict[str, Any]:
    """Compute BAR free energies from foreign-work energy table CSVs."""
    rf = _require_rustfep()
    try:
        return dict(
            rf.foreign_bar(
                tables,
                temperature=float(temperature),
                skip=skip,
                stride=int(stride),
            )
        )
    except (rf.InputError, ValueError) as exc:
        raise InputError(str(exc)) from exc


def read_energy_file(
    source: str | os.PathLike[str] | bytes | bytearray,
    n_states: int,
    n_offdiag: int = 0,
) -> dict[str, Any]:
    """Read a Q binary `.en` energy file (path or bytes)."""
    rf = _require_rustfep()
    try:
        return dict(rf.read_energy_file(source, int(n_states), int(n_offdiag)))
    except (rf.InputError, ValueError) as exc:
        raise InputError(str(exc)) from exc


def table_columns(
    n_states: int,
    n_targets: int = 0,
    neq: bool = False,
    rest: bool = False,
) -> list[str]:
    """Return canonical energy-table CSV column names."""
    rf = _require_rustfep()
    return list(
        rf.table_columns(
            int(n_states), int(n_targets), neq=bool(neq), rest=bool(rest)
        )
    )


__all__ = [
    "foreign_bar",
    "qfep",
    "read_energy_file",
    "table_columns",
]
