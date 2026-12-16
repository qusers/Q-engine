"""Energies of a run (RunResult), of one frame (FrameEnergies), and the energy table.

RunResult has the fields of QGPU's `qgpu.energy.RunResult` (Q branch
feature/qgpu_support_python_api @ cd41722fde) with the same names, shapes and
meanings, plus the extras of the energy table (specifications/energy-table.md,
rustfep::energy_table).
All energies in kcal/mol, temperatures in K.
"""

import csv
from dataclasses import dataclass, field
import io
import os

import numpy as np

from . import _native
from .errors import InputError

SYSTEM_TERM_NAMES = tuple(_native.SYSTEM_TERMS)
Q_TERM_NAMES = tuple(_native.Q_TERMS)
ENERGY_AND_TEMPERATURE_NAMES = tuple(_native.ENERGY_AND_TEMPERATURE)


def _f64(b, shape):
    return np.frombuffer(b, dtype="<f8").astype(np.float64).reshape(shape)


def _arrays(frames):
    """numpy arrays of a native Frames object (rustfep::energy_table::Frame records)."""
    d = frames.arrays()
    n, s, m = len(frames), d["n_states"], d["n_targets"]
    neq = _f64(d["neq"], (n, 3)) if d["has_neq"] else None
    return {
        "n_targets": m,
        "has_neq": bool(d["has_neq"]),
        "neq_lambda": neq[:, 0].copy() if neq is not None else None,
        "neq_dudl": neq[:, 1].copy() if neq is not None else None,
        "neq_work": neq[:, 2].copy() if neq is not None else None,
        "rest_scale": d["rest_scale"],
        "foreign_rest": np.frombuffer(d["foreign_rest"], dtype="<f8") if m else None,
        "softcore_method": d["softcore_method"],
        "softcore_parameters": d["softcore_parameters"],
        "foreign_lambdas": _f64(d["foreign_lambdas"], (n, m)) if m else None,
        "foreign_work": _f64(d["foreign_work"], (n, m)) if m else None,
        "steps": _f64(d["steps"], (n,)).astype(np.int64),
        "time_ps": _f64(d["time_ps"], (n,)),
        "lambdas": _f64(d["lambdas"], (n, s)),
        "et": _f64(d["energy_and_temperature"], (n, len(ENERGY_AND_TEMPERATURE_NAMES))),
        "system": _f64(d["system"], (n, len(SYSTEM_TERM_NAMES))),
        "q": _f64(d["q"], (n, s, len(Q_TERM_NAMES))),
    }


@dataclass(frozen=True, eq=False)
class RunResult:
    """Energies of one Engine.run().

    q_energy[f, s] is the Q energy of state s at frame f, unweighted by lambda
    but at the source REST2 scale. Frames are the rows of the energy table,
    sampled when step > 0 and step % energy == 0.
    The final_* values are Q's energies after the last step (qdyn's FINAL block); they
    are not a table row.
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
    # extras (the energy table's columns)
    time_ps: np.ndarray          # (n_frames,)
    temperature: np.ndarray      # (n_frames,) Q's Temp (all atoms), the table's Temp
    tfree: np.ndarray
    tfree_solute: np.ndarray
    tfree_solvent: np.ndarray
    q_terms: np.ndarray          # (n_frames, n_states, n_q_terms): SUM_k, Ubond_k, ...
    system_terms: np.ndarray     # (n_frames, n_sys_terms): p_Ubond, ..., Urestr
    final_temperature: float
    final_tfree: float
    final_tfree_solute: float
    final_tfree_solvent: float
    final_q_terms: np.ndarray    # (n_states, n_q_terms)
    final_system_terms: np.ndarray  # (n_sys_terms,)
    # runs with [foreign_lambdas] (else None):
    foreign_lambdas: object      # (n_targets,) target state-2 weights
    foreign_work: object         # (n_frames, n_targets) H(target) - H(source), kcal/mol
    final_foreign_work: object   # (n_targets,) H(target) - H(source) of the final state, kcal/mol
    softcore_method: object      # "gapsys", "beutler", or "none" (linear FEP)
    softcore_parameters: object  # Gapsys (alpha_lj, alpha_q, sigma_q); Beutler (alpha_lj, alpha_c); ()
    n_steps: int
    stepsize: float              # fs
    log: str = field(repr=False)
    _energy_file: bytes = field(repr=False)
    _frames: object = field(repr=False)
    neq_work: object = None      # NEQ ([lambda_scaling]) runs: accumulated work, kcal/mol
    # NEQ runs, per frame (the table's neq_* columns; else None):
    neq_lambda: object = None       # (n_frames,) switched lambda of state 1 at the step
    neq_dudl: object = None         # (n_frames,) dU/dlambda at the step, kcal/mol
    neq_work_frames: object = None  # (n_frames,) work accumulated after the step, kcal/mol
    q_term_names: tuple = Q_TERM_NAMES
    system_term_names: tuple = SYSTEM_TERM_NAMES
    rest_scale: float = 1.0       # effective source scale
    foreign_rest: object = None   # (n_targets,) effective target scales, else None

    @property
    def has_rest(self):
        """Whether the source or any foreign target uses nonunit REST2 scaling."""
        return self.rest_scale != 1.0 or (
            self.foreign_rest is not None and bool(np.any(self.foreign_rest != 1.0))
        )

    @property
    def n_frames(self):
        return len(self.steps)

    @property
    def n_states(self):
        return len(self.lambdas)

    def energy_file_bytes(self):
        """Q records for inspection, even when no file was written.

        These bytes cannot encode REST2 scales. Never pass REST2 bytes to qfep;
        use append_csv() to keep the Hamiltonian metadata with the energies.
        """
        return self._energy_file

    def write_energy_file(self, path):
        if self.has_rest:
            raise ValueError("Q energy files cannot store REST2 scales; use append_csv()")
        with open(path, "wb") as f:
            f.write(self._energy_file)

    @classmethod
    def _from_native(cls, d, stepsize):
        a, f = _arrays(d["frames"]), _arrays(d["final"])
        if d.get("neq_work") is not None and a["neq_lambda"] is None:
            # A NEQ run without energy frames: empty per-frame arrays.
            a.update(neq_lambda=np.empty(0), neq_dudl=np.empty(0), neq_work=np.empty(0))
        et, fet = a["et"], f["et"][0]
        n_targets = f["n_targets"] or a["n_targets"]
        if n_targets:
            foreign_lambdas = (
                f["foreign_lambdas"][0]
                if f["foreign_lambdas"] is not None
                else a["foreign_lambdas"][0]
            )
            foreign_work = (
                a["foreign_work"]
                if a["foreign_work"] is not None
                else np.empty((0, n_targets), dtype=np.float64)
            )
            final_foreign_work = (
                f["foreign_work"][0] if f["foreign_work"] is not None else None
            )
            softcore_method = f["softcore_method"] or a["softcore_method"]
            params = (
                f["softcore_parameters"]
                if f["softcore_parameters"] is not None
                else a["softcore_parameters"]
            )
            softcore_parameters = tuple(params) if params is not None else None
        else:
            foreign_lambdas = None
            foreign_work = None
            final_foreign_work = None
            softcore_method = None
            softcore_parameters = None
        return cls(
            lambdas=f["lambdas"][0],
            steps=a["steps"],
            q_energy=a["q"][:, :, 0],
            upot=et[:, 1], ukin=et[:, 2], utot=et[:, 0],
            final_q=f["q"][0, :, 0],
            final_upot=float(fet[1]), final_ukin=float(fet[2]), final_utot=float(fet[0]),
            time_ps=a["time_ps"],
            temperature=et[:, 3], tfree=et[:, 4], tfree_solute=et[:, 5],
            tfree_solvent=et[:, 6],
            q_terms=a["q"], system_terms=a["system"],
            final_temperature=float(fet[3]), final_tfree=float(fet[4]),
            final_tfree_solute=float(fet[5]), final_tfree_solvent=float(fet[6]),
            final_q_terms=f["q"][0], final_system_terms=f["system"][0],
            foreign_lambdas=foreign_lambdas,
            foreign_work=foreign_work,
            final_foreign_work=final_foreign_work,
            softcore_method=softcore_method,
            softcore_parameters=softcore_parameters,
            rest_scale=f["rest_scale"],
            foreign_rest=f["foreign_rest"],
            n_steps=int(d["n_steps"]),
            neq_work=(float(d["neq_work"]) if d.get("neq_work") is not None else None),
            neq_lambda=a["neq_lambda"],
            neq_dudl=a["neq_dudl"],
            neq_work_frames=a["neq_work"],
            stepsize=float(stepsize),
            log=d["log"],
            _energy_file=bytes(d["energy_file_bytes"]),
            _frames=d["frames"],
        )

    # ---- the energy table (rustfep::energy_table, the writer of `--energy-table`)

    @property
    def n_targets(self):
        return 0 if self.foreign_work is None else self.foreign_work.shape[1]

    def table_columns(self):
        """Column names for this run alone, before widening a shared table."""
        return table_columns(self.n_states, self.n_targets, neq=self.neq_lambda is not None,
                             rest=self.has_rest)

    def append_csv(self, path, run, if_exists="error"):
        """Appends this run's frames to the energy table at `path`, with the library's
        writer (as `rustfep qdyn --energy-table path --run run`): header once, refusal
        (ValueError, file untouched) of a file with another header, reals in Rust's {:?}
        form. A label already in the table is refused (if_exists="error"), added as the
        next part ("continue": more sampling) or replaced ("replace"). Writes nothing for
        a run without energy frames."""
        try:
            self._frames.append(os.fspath(path), str(run), str(if_exists))
        except ValueError as e:
            raise InputError(str(e)) from None

    def to_records(self, run, part=1):
        """The table rows as dicts (pandas: DataFrame.from_records)."""
        cols = self.table_columns()
        text = {"run", "softcore_method"}
        ints = {"part", "step"}

        def value(c, v):
            if c in text:
                return v
            if c in ints:
                return int(v)
            return float(v) if v != "" else float("nan")

        return [{c: value(c, v) for c, v in zip(cols, row, strict=True)}
                for row in csv.reader(io.StringIO(self._frames.rows(str(run), int(part))))]

    def to_dataframe(self, run, part=1):
        """The table as a pandas DataFrame (needs pandas)."""
        import pandas as pd
        return pd.DataFrame.from_records(self.to_records(run, part), columns=self.table_columns())


def table_columns(n_states, n_targets=0, neq=False, rest=False):
    """Energy table columns for n_states states and n_targets foreign targets.

    rest=True adds source and target scales and names work columns rest_W_k.
    neq=True adds neq_lambda, neq_dUdl and neq_work for switching runs.
    """
    return _native.table_header(n_states, n_targets, bool(neq), bool(rest)).rstrip("\n").split(",")


def foreign_bar(tables, temperature=298.0, skip=None, stride=1):
    """BAR on the foreign works of energy tables (rustfep::foreign_bar, `rustfep bar`):
    QligFEP's analyze_fhe estimator and diagnostics, one run label per window run.
    REST2 tables are refused because lambda alone cannot identify the Hamiltonian.

    `tables`: a path or a list of paths. `skip` (default 100) discards the first
    records of every run, then every `stride`-th is kept. Returns the result dict
    (the keys of `rustfep bar`'s PREFIX.json)."""
    import json
    if isinstance(tables, (str, os.PathLike)):
        tables = [tables]
    texts = []
    for t in tables:
        with open(t) as fh:
            texts.append((os.fspath(t), fh.read()))
    if skip is None:
        skip = _native.FOREIGN_BAR_DEFAULT_SKIP
    try:
        return json.loads(_native.foreign_bar(texts, float(temperature), int(skip), int(stride)))
    except ValueError as e:
        raise InputError(str(e)) from None


@dataclass(frozen=True, eq=False)
class FrameEnergies:
    """Energies and forces of one set of coordinates (Engine.compute())."""

    lambdas: np.ndarray          # (n_states,)
    q_energy: np.ndarray         # (n_states,) source-scaled, lambda-unweighted Q totals
    upot: float                  # the lambda-weighted potential energy
    q_terms: np.ndarray          # (n_states, n_q_terms)
    system_terms: np.ndarray     # (n_sys_terms,)
    forces: np.ndarray           # (n_atoms, 3) kcal/(mol Å): minus the gradient
    foreign_lambdas: object = None  # (n_targets,) target state-2 weights, if configured
    foreign_work: object = None     # (n_targets,) H(target) - H(source), kcal/mol
    q_term_names: tuple = Q_TERM_NAMES
    system_term_names: tuple = SYSTEM_TERM_NAMES
    rest_scale: float = 1.0       # effective source scale
    foreign_rest: object = None   # (n_targets,) effective target scales, else None

    @property
    def gradient(self):
        return -self.forces

    @classmethod
    def _from_native(cls, d, n_atoms):
        f = _arrays(d["frame"])
        grad = _f64(d["gradient"], (n_atoms, 3))
        return cls(
            lambdas=f["lambdas"][0],
            q_energy=f["q"][0, :, 0],
            upot=float(f["et"][0, 1]),
            q_terms=f["q"][0],
            system_terms=f["system"][0],
            forces=-grad,
            rest_scale=f["rest_scale"],
            foreign_rest=f["foreign_rest"],
            foreign_lambdas=(f["foreign_lambdas"][0] if f["n_targets"] else None),
            foreign_work=(f["foreign_work"][0] if f["n_targets"] else None),
        )


def read_energy_file(source, n_states, n_offdiag=0):
    """Reads a Q energy file (path or bytes) as qfep does.

    Returns a dict: `records` (n_frames, n_states, 15) with the fields of Q's
    q_energies in file order (`RECORD_FIELDS`), `offdiag` (n_frames, n_offdiag, 4)
    as (i, j, Hij, rkl).
    """
    data = source if isinstance(source, (bytes, bytearray)) else open(source, "rb").read()
    try:
        s, o, n = _native.read_energy_file(bytes(data), n_states, n_offdiag)
    except ValueError as e:
        raise InputError(str(e)) from None
    return {"records": _f64(s, (n, n_states, 15)), "offdiag": _f64(o, (n, n_offdiag, 4))}


RECORD_FIELDS = ("lambda", "total", "bond", "angle", "torsion", "improper", "qx_el", "qx_vdw",
                 "qq_el", "qq_vdw", "qp_el", "qp_vdw", "qw_el", "qw_vdw", "restraint")
