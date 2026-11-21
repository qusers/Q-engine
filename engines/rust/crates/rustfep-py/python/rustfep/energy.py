"""Energies of a run (RunResult), of one frame (FrameEnergies), and the energy table.

RunResult has the fields of QGPU's `qgpu.energy.RunResult` (Q branch
feature/qgpu_support_python_api @ cd41722fde) with the same names, shapes and
meanings, plus the extras of the energy table (docs/python-api.md).
All energies in kcal/mol, temperatures in K.
"""

from dataclasses import dataclass, field
import os

import numpy as np

from . import _native

SYSTEM_TERM_NAMES = tuple(_native.SYSTEM_TERMS)
Q_TERM_NAMES = tuple(_native.Q_TERMS)
_TOTALS = ("Utot", "Upot", "Ukin", "T", "Tfree", "Tfree_solute", "Tfree_solvent")


def _f64(b, shape):
    return np.frombuffer(b, dtype="<f8").astype(np.float64).reshape(shape)


@dataclass(frozen=True, eq=False)
class RunResult:
    """Energies of one Engine.run().

    q_energy[f, s] is the Q energy of state s at frame f, unweighted (as in the .en
    file). Frames are the energy-file steps: step > 0 and step % energy == 0.
    The final_* values are Q's energies after the last step (qdyn's FINAL block).
    """

    # QGPU's RunResult
    lambdas: np.ndarray          # (n_states,)
    steps: np.ndarray            # (n_frames,)
    q_energy: np.ndarray         # (n_frames, n_states)
    upot: np.ndarray             # (n_frames,)
    ukin: np.ndarray
    utot: np.ndarray
    final_q: np.ndarray          # (n_states,)
    final_upot: float
    final_ukin: float
    final_utot: float
    # extras
    temperature: np.ndarray      # (n_frames,) Q's Temp (all atoms)
    tfree: np.ndarray
    tfree_solute: np.ndarray
    tfree_solvent: np.ndarray
    q_terms: np.ndarray          # (n_frames, n_states, n_q_terms)
    system_terms: np.ndarray     # (n_frames, n_sys_terms)
    final_temperature: float
    final_tfree: float
    final_tfree_solute: float
    final_tfree_solvent: float
    final_q_terms: np.ndarray    # (n_states, n_q_terms)
    final_system_terms: np.ndarray  # (n_sys_terms,)
    n_steps: int                 # steps of the run (the final row's step)
    stepsize: float              # fs
    log: str = field(repr=False)
    _energy_file: bytes = field(repr=False)
    q_term_names: tuple = Q_TERM_NAMES
    system_term_names: tuple = SYSTEM_TERM_NAMES

    @property
    def n_frames(self):
        return len(self.steps)

    @property
    def n_states(self):
        return len(self.lambdas)

    def energy_file_bytes(self):
        """The run's Q energy file (.en) as bytes, also when no file was written."""
        return self._energy_file

    def write_energy_file(self, path):
        with open(path, "wb") as f:
            f.write(self._energy_file)

    @classmethod
    def _from_native(cls, d, stepsize):
        n_states = len(d["final_q_energy"]) // 8
        steps = _f64(d["steps"], (-1,))
        n = len(steps)
        nq, ns = len(Q_TERM_NAMES), len(SYSTEM_TERM_NAMES)
        col = {k: _f64(d[k], (n,)) for k in
               ("upot", "ukin", "utot", "temperature", "tfree", "tfree_solute", "tfree_solvent")}
        fin = {k: float(_f64(d["final_" + k], (1,))[0]) for k in
               ("upot", "ukin", "utot", "temperature", "tfree", "tfree_solute", "tfree_solvent")}
        return cls(
            lambdas=_f64(d["final_lambdas"], (n_states,)),
            steps=steps.astype(np.int64),
            q_energy=_f64(d["q_energy"], (n, n_states)),
            upot=col["upot"], ukin=col["ukin"], utot=col["utot"],
            final_q=_f64(d["final_q_energy"], (n_states,)),
            final_upot=fin["upot"], final_ukin=fin["ukin"], final_utot=fin["utot"],
            temperature=col["temperature"], tfree=col["tfree"],
            tfree_solute=col["tfree_solute"], tfree_solvent=col["tfree_solvent"],
            q_terms=_f64(d["q_terms"], (n, n_states, nq)),
            system_terms=_f64(d["system_terms"], (n, ns)),
            final_temperature=fin["temperature"], final_tfree=fin["tfree"],
            final_tfree_solute=fin["tfree_solute"], final_tfree_solvent=fin["tfree_solvent"],
            final_q_terms=_f64(d["final_q_terms"], (n_states, nq)),
            final_system_terms=_f64(d["final_system_terms"], (ns,)),
            n_steps=int(d["n_steps"]),
            stepsize=float(stepsize),
            log=d["log"],
            _energy_file=bytes(d["energy_file_bytes"]),
        )

    # ---- the energy table

    def table_columns(self):
        """The energy table's column names (docs/python-api.md)."""
        return table_columns(self.n_states)

    def table_rows(self, run):
        """The table rows: one per frame, then the final state (step = n_steps).

        Each row is a list: run label, step (int), then floats.
        """
        rows = []
        n = self.n_frames
        for f in range(n + 1):
            final = f == n
            step = self.n_steps if final else int(self.steps[f])
            if final:
                totals = [self.final_utot, self.final_upot, self.final_ukin, self.final_temperature,
                          self.final_tfree, self.final_tfree_solute, self.final_tfree_solvent]
                sysv, qv, eq = self.final_system_terms, self.final_q_terms, self.final_q
            else:
                totals = [self.utot[f], self.upot[f], self.ukin[f], self.temperature[f],
                          self.tfree[f], self.tfree_solute[f], self.tfree_solvent[f]]
                sysv, qv, eq = self.system_terms[f], self.q_terms[f], self.q_energy[f]
            reals = [step * self.stepsize / 1000.0, *self.lambdas, *totals, *sysv]
            for s in range(self.n_states):
                reals += [eq[s], *qv[s]]
            rows.append([str(run), step, *[float(x) for x in reals]])
        return rows

    def append_csv(self, path, run):
        """Appends this run's rows to the energy table at `path` (header written once).

        Appending to a file whose header differs raises ValueError (nothing is written).
        Reals are written in Rust's shortest round-trip form: float(text) is the value.
        """
        append_csv(path, self.table_columns(), self.table_rows(run))

    def to_records(self, run):
        """The table as a list of dicts (pandas: DataFrame.from_records)."""
        cols = self.table_columns()
        return [dict(zip(cols, row)) for row in self.table_rows(run)]

    def to_dataframe(self, run):
        """The table as a pandas DataFrame (needs pandas)."""
        import pandas as pd
        return pd.DataFrame.from_records(self.to_records(run), columns=self.table_columns())


def table_columns(n_states):
    cols = ["run", "step", "time_ps", *[f"lambda_{k}" for k in range(1, n_states + 1)],
            *_TOTALS, *SYSTEM_TERM_NAMES]
    for k in range(1, n_states + 1):
        cols += [f"EQ_{k}", *[f"{name}_{k}" for name in Q_TERM_NAMES]]
    return cols


def _csv_field(text):
    if any(c in text for c in ',"\n\r'):
        return '"' + text.replace('"', '""') + '"'
    return text


def append_csv(path, columns, rows):
    header = ",".join(columns)
    exists = os.path.exists(path) and os.path.getsize(path) > 0
    if exists:
        with open(path, "r", newline="") as f:
            first = f.readline().rstrip("\r\n")
        if first != header:
            raise ValueError(f"{path}: the header differs from this table's "
                             f"({len(first.split(','))} vs {len(columns)} columns); not appended")
    lines = [] if exists else [header]
    for row in rows:
        run, step, reals = row[0], row[1], row[2:]
        text = _native.format_reals(np.asarray(reals, dtype="<f8").tobytes())
        lines.append(",".join([_csv_field(run), str(step), *text]))
    with open(path, "a", newline="") as f:
        f.write("".join(line + "\n" for line in lines))


@dataclass(frozen=True, eq=False)
class FrameEnergies:
    """Energies and forces of one set of coordinates (Engine.compute())."""

    lambdas: np.ndarray          # (n_states,)
    q_energy: np.ndarray         # (n_states,) unweighted Q energies (the .en totals)
    upot: float                  # the lambda-weighted potential energy
    q_terms: np.ndarray          # (n_states, n_q_terms)
    system_terms: np.ndarray     # (n_sys_terms,)
    forces: np.ndarray           # (n_atoms, 3) kcal/(mol Å): minus the gradient
    q_term_names: tuple = Q_TERM_NAMES
    system_term_names: tuple = SYSTEM_TERM_NAMES

    @property
    def gradient(self):
        return -self.forces

    @classmethod
    def _from_native(cls, d, n_atoms):
        n_states = len(d["lambdas"]) // 8
        nq, ns = len(Q_TERM_NAMES), len(SYSTEM_TERM_NAMES)
        grad = _f64(d["gradient"], (n_atoms, 3))
        return cls(
            lambdas=_f64(d["lambdas"], (n_states,)),
            q_energy=_f64(d["q_energy"], (n_states,)),
            upot=float(_f64(d["upot"], (1,))[0]),
            q_terms=_f64(d["q_terms"], (n_states, nq)),
            system_terms=_f64(d["system_terms"], (ns,)),
            forces=-grad,
        )


def read_energy_file(source, n_states, n_offdiag=0):
    """Reads a Q energy file (path or bytes) as qfep does.

    Returns a dict: `records` (n_frames, n_states, 15) with the fields of Q's
    q_energies in file order (`RECORD_FIELDS`), `offdiag` (n_frames, n_offdiag, 4)
    as (i, j, Hij, rkl).
    """
    data = source if isinstance(source, (bytes, bytearray)) else open(source, "rb").read()
    s, o, n = _native.read_energy_file(bytes(data), n_states, n_offdiag)
    return {"records": _f64(s, (n, n_states, 15)), "offdiag": _f64(o, (n, n_offdiag, 4))}


RECORD_FIELDS = ("lambda", "total", "bond", "angle", "torsion", "improper", "qx_el", "qx_vdw",
                 "qq_el", "qq_vdw", "qp_el", "qp_vdw", "qw_el", "qw_vdw", "restraint")
