"""Unified `RunResult` and `FrameEnergies` containers across all `q_engine` backends."""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .errors import InputError, UnsupportedCapabilityError


@dataclass(frozen=True, eq=False)
class RunResult:
    """Energies and observables from a single `Engine.run()`.

    All energies are in kcal/mol, temperatures in K, `stepsize` in fs, `time_ps` in ps.
    `steps` is guaranteed to have dtype `np.int64`, and `foreign_*` fields are all `None`
    when `n_targets == 0` across every backend.
    """

    # ---- Core fields (guaranteed non-None on EVERY backend)
    lambdas: np.ndarray  # (n_states,) float64
    steps: np.ndarray  # (n_frames,) int64
    q_energy: np.ndarray  # (n_frames, n_states) float64
    upot: np.ndarray  # (n_frames,) float64
    ukin: np.ndarray  # (n_frames,) float64
    utot: np.ndarray  # (n_frames,) float64
    final_q: np.ndarray  # (n_states,) float64
    final_upot: float
    final_ukin: float
    final_utot: float
    n_steps: int
    stepsize: float  # fs
    rest_scale: float = 1.0

    # ---- Foreign work (None iff n_targets == 0 on EVERY backend)
    foreign_lambdas: np.ndarray | None = None  # (n_targets,) float64
    foreign_work: np.ndarray | None = None  # (n_frames, n_targets) float64
    final_foreign_work: np.ndarray | None = None  # (n_targets,) float64
    foreign_rest: np.ndarray | None = None  # (n_targets,) float64

    # ---- Extended fields (populated by rust; None on qgpu unless exposed)
    time_ps: np.ndarray | None = None  # (n_frames,) float64
    temperature: np.ndarray | None = None  # (n_frames,) float64
    tfree: np.ndarray | None = None
    tfree_solute: np.ndarray | None = None
    tfree_solvent: np.ndarray | None = None
    q_terms: np.ndarray | None = None  # (n_frames, n_states, n_q_terms)
    system_terms: np.ndarray | None = None  # (n_frames, n_sys_terms)
    final_temperature: float | None = None
    final_tfree: float | None = None
    final_tfree_solute: float | None = None
    final_tfree_solvent: float | None = None
    final_q_terms: np.ndarray | None = None
    final_system_terms: np.ndarray | None = None
    softcore_method: str | None = None
    softcore_parameters: tuple[float, ...] | None = None
    neq_work: float | None = None
    neq_lambda: np.ndarray | None = None
    neq_dudl: np.ndarray | None = None
    neq_work_frames: np.ndarray | None = None
    log: str = field(default="", repr=False)
    _backend_result: Any = field(default=None, repr=False)
    _energy_file_bytes: bytes | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "lambdas", np.asarray(self.lambdas, dtype=np.float64))
        object.__setattr__(self, "steps", np.asarray(self.steps, dtype=np.int64))
        object.__setattr__(self, "q_energy", np.asarray(self.q_energy, dtype=np.float64))
        object.__setattr__(self, "upot", np.asarray(self.upot, dtype=np.float64))
        object.__setattr__(self, "ukin", np.asarray(self.ukin, dtype=np.float64))
        object.__setattr__(self, "utot", np.asarray(self.utot, dtype=np.float64))
        object.__setattr__(self, "final_q", np.asarray(self.final_q, dtype=np.float64))
        object.__setattr__(self, "final_upot", float(self.final_upot))
        object.__setattr__(self, "final_ukin", float(self.final_ukin))
        object.__setattr__(self, "final_utot", float(self.final_utot))
        object.__setattr__(self, "n_steps", int(self.n_steps))
        object.__setattr__(self, "stepsize", float(self.stepsize))
        object.__setattr__(self, "rest_scale", float(self.rest_scale))

        # Normalize empty / 0-width foreign arrays to None consistently
        fl = self.foreign_lambdas
        if fl is not None:
            fl_arr = np.asarray(fl, dtype=np.float64).ravel()
            if fl_arr.size == 0:
                object.__setattr__(self, "foreign_lambdas", None)
                object.__setattr__(self, "foreign_work", None)
                object.__setattr__(self, "final_foreign_work", None)
                object.__setattr__(self, "foreign_rest", None)
            else:
                n_targets = fl_arr.size
                object.__setattr__(self, "foreign_lambdas", fl_arr)
                if self.foreign_work is not None:
                    fw_arr = np.asarray(self.foreign_work, dtype=np.float64).reshape(
                        -1, n_targets
                    )
                    object.__setattr__(self, "foreign_work", fw_arr)
                else:
                    object.__setattr__(
                        self,
                        "foreign_work",
                        np.empty((len(self.steps), n_targets), dtype=np.float64),
                    )
                if self.final_foreign_work is not None:
                    object.__setattr__(
                        self,
                        "final_foreign_work",
                        np.asarray(self.final_foreign_work, dtype=np.float64).ravel(),
                    )
                if self.foreign_rest is not None:
                    fr_arr = np.asarray(self.foreign_rest, dtype=np.float64).ravel()
                    if fr_arr.size == 0:
                        fr_arr = np.ones(n_targets, dtype=np.float64)
                    object.__setattr__(self, "foreign_rest", fr_arr)
                else:
                    object.__setattr__(
                        self, "foreign_rest", np.ones(n_targets, dtype=np.float64)
                    )
        else:
            object.__setattr__(self, "foreign_work", None)
            object.__setattr__(self, "final_foreign_work", None)
            object.__setattr__(self, "foreign_rest", None)

    @property
    def n_frames(self) -> int:
        return len(self.steps)

    @property
    def n_states(self) -> int:
        return len(self.lambdas)

    @property
    def n_targets(self) -> int:
        return 0 if self.foreign_work is None else int(self.foreign_work.shape[1])

    @property
    def has_rest(self) -> bool:
        """Whether the source or any foreign target uses nonunit REST2 scaling."""
        return self.rest_scale != 1.0 or (
            self.foreign_rest is not None and bool(np.any(self.foreign_rest != 1.0))
        )

    def energy_file_bytes(self) -> bytes:
        """Return Q binary `.en` record bytes if available."""
        if self._backend_result is not None and hasattr(
            self._backend_result, "energy_file_bytes"
        ):
            return bytes(self._backend_result.energy_file_bytes())
        if self._energy_file_bytes is not None:
            return self._energy_file_bytes
        raise UnsupportedCapabilityError(
            "This RunResult does not carry binary Q .en bytes"
        )

    def write_energy_file(self, path: str | os.PathLike[str]) -> Path:
        """Write binary Q `.en` records to `path`."""
        if self.has_rest:
            raise InputError(
                "Q energy files cannot store REST2 scales; use append_csv() instead"
            )
        target = Path(path)
        if self._backend_result is not None and hasattr(
            self._backend_result, "write_energy_file"
        ):
            target.parent.mkdir(parents=True, exist_ok=True)
            self._backend_result.write_energy_file(os.fspath(target))
            return target
        data = self.energy_file_bytes()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return target

    def table_columns(self) -> list[str]:
        """Return column names for CSV / record export."""
        if self._backend_result is not None and hasattr(
            self._backend_result, "table_columns"
        ):
            return list(self._backend_result.table_columns())
        cols = ["run", "part", "step", "time_ps"]
        cols.extend(f"lambda_{s + 1}" for s in range(self.n_states))
        cols.extend(["Utot", "Upot", "Ukin"])
        cols.extend(f"Q_{s + 1}" for s in range(self.n_states))
        if self.has_rest:
            cols.append("rest_scale")
        if self.n_targets:
            for k in range(self.n_targets):
                cols.append(f"foreign_lambda_{k + 1}")
                if self.has_rest:
                    cols.append(f"foreign_rest_{k + 1}")
                    cols.append(f"rest_W_{k + 1}")
                else:
                    cols.append(f"W_{k + 1}")
        return cols

    def to_records(self, run: str, part: int = 1) -> list[dict[str, Any]]:
        """Return energy frames as dicts (compatible with `pandas.DataFrame.from_records`)."""
        if self._backend_result is not None and hasattr(
            self._backend_result, "to_records"
        ):
            return list(self._backend_result.to_records(str(run), int(part)))
        records: list[dict[str, Any]] = []
        time_ps = (
            self.time_ps
            if self.time_ps is not None
            else self.steps.astype(np.float64) * (self.stepsize / 1000.0)
        )
        for i in range(self.n_frames):
            row: dict[str, Any] = {
                "run": str(run),
                "part": int(part),
                "step": int(self.steps[i]),
                "time_ps": float(time_ps[i]),
            }
            for s in range(self.n_states):
                row[f"lambda_{s + 1}"] = float(self.lambdas[s])
            row["Utot"] = float(self.utot[i])
            row["Upot"] = float(self.upot[i])
            row["Ukin"] = float(self.ukin[i])
            for s in range(self.n_states):
                row[f"Q_{s + 1}"] = float(self.q_energy[i, s])
            if self.has_rest:
                row["rest_scale"] = float(self.rest_scale)
            if (
                self.n_targets
                and self.foreign_lambdas is not None
                and self.foreign_work is not None
            ):
                for k in range(self.n_targets):
                    row[f"foreign_lambda_{k + 1}"] = float(self.foreign_lambdas[k])
                    if self.has_rest and self.foreign_rest is not None:
                        row[f"foreign_rest_{k + 1}"] = float(self.foreign_rest[k])
                        row[f"rest_W_{k + 1}"] = float(self.foreign_work[i, k])
                    else:
                        row[f"W_{k + 1}"] = float(self.foreign_work[i, k])
            records.append(row)
        return records

    def to_dataframe(self, run: str, part: int = 1) -> Any:
        """Return energy frames as a `pandas.DataFrame` (requires `pandas`)."""
        if self._backend_result is not None and hasattr(
            self._backend_result, "to_dataframe"
        ):
            return self._backend_result.to_dataframe(str(run), int(part))
        import pandas as pd

        return pd.DataFrame.from_records(
            self.to_records(run, part), columns=self.table_columns()
        )

    def append_csv(
        self,
        path: str | os.PathLike[str],
        run: str,
        if_exists: str = "error",
    ) -> None:
        """Append this run's frames to an energy table CSV at `path`.

        When backed by `rustfep`, delegates directly to Rust's native energy-table writer.
        Otherwise writes a compatible CSV table supporting `if_exists` in
        `{"error", "continue", "replace"}`.
        """
        if self._backend_result is not None and hasattr(
            self._backend_result, "append_csv"
        ):
            try:
                self._backend_result.append_csv(os.fspath(path), str(run), str(if_exists))
            except ValueError as exc:
                raise InputError(str(exc)) from exc
            return

        if if_exists not in ("error", "continue", "replace"):
            raise InputError(
                f"if_exists must be 'error', 'continue', or 'replace', got {if_exists!r}"
            )
        if self.n_frames == 0:
            return

        target = Path(path)
        cols = self.table_columns()
        run_str = str(run)
        existing_rows: list[list[str]] = []
        part = 1

        if target.exists() and target.stat().st_size > 0:
            with target.open("r", newline="") as fh:
                reader = list(csv.reader(fh))
            if not reader or reader[0] != cols:
                raise InputError(
                    f"Existing CSV header at {target} does not match expected columns"
                )
            body = reader[1:]
            matching = [row for row in body if row and row[0] == run_str]
            if matching:
                if if_exists == "error":
                    raise InputError(f"run {run_str!r} already exists in {target}")
                if if_exists == "continue":
                    part = max(int(row[1]) for row in matching) + 1
                    existing_rows = body
                elif if_exists == "replace":
                    existing_rows = [row for row in body if not row or row[0] != run_str]
            else:
                existing_rows = body

        new_records = self.to_records(run_str, part=part)
        new_rows = [[str(rec[c]) for c in cols] for rec in new_records]

        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(cols)
            writer.writerows(existing_rows)
            writer.writerows(new_rows)


@dataclass(frozen=True, eq=False)
class FrameEnergies:
    """Single-point energies and forces returned by `Engine.compute()`."""

    lambdas: np.ndarray  # (n_states,) float64
    q_energy: np.ndarray  # (n_states,) float64
    upot: float
    q_terms: np.ndarray  # (n_states, n_q_terms) float64
    system_terms: np.ndarray  # (n_sys_terms,) float64
    forces: np.ndarray  # (n_atoms, 3) float64, kcal/(mol A)
    foreign_lambdas: np.ndarray | None = None
    foreign_work: np.ndarray | None = None
    q_term_names: tuple[str, ...] = ()
    system_term_names: tuple[str, ...] = ()
    rest_scale: float = 1.0
    foreign_rest: np.ndarray | None = None

    @property
    def gradient(self) -> np.ndarray:
        return -self.forces


__all__ = ["FrameEnergies", "RunResult"]
