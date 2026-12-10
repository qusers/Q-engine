"""The in-process engine: load a Q system once, run many times.

    engine = rustfep.Engine("md_0500_0500.inp")    # topology, FEP file, restart read once
    first = engine.run()                           # one `rustfep qdyn` run
    engine.update_config(lambdas=(0.6, 0.4), energy_file="md_0600_0400.en")
    second = engine.run()                          # continues from the state the first left

Every run() is the `rustfep qdyn` run of `engine.input_text` started from the
engine's state (what a restart file carries: coordinates, velocities, box,
water-polarisation averages), so a sequence of runs equals the chain of qdyn
runs that pass restart files (docs/python-api.md).
"""

from collections.abc import Sequence
import os
from pathlib import Path

import numpy as np

from . import _inp, _native
from .energy import FrameEnergies, RunResult

_PLACEHOLDER = {"energy": "rustfep_memory.en", "trajectory": "rustfep_memory.dcd"}
_STATE_FILE = "rustfep_state.re"


class _Keep:
    def __repr__(self):
        return "<keep>"


_KEEP = _Keep()

# update_config() parameter -> (section, key, formatter)
_SETTINGS = {
    "steps": ("MD", "steps", lambda v: str(int(v))),
    "stepsize": ("MD", "stepsize", _inp.real),
    "temperature": ("MD", "temperature", _inp.real),
    "bath_coupling": ("MD", "bath_coupling", _inp.real),
    "seed": ("MD", "random_seed", lambda v: str(int(v))),
    "initial_temperature": ("MD", "initial_temperature", _inp.real),
    "rest_scale": ("MD", "rest_scale", _inp.real),
    "shake_solvent": ("MD", "shake_solvent", _inp.onoff),
    "shake_solute": ("MD", "shake_solute", _inp.onoff),
    "shake_hydrogens": ("MD", "shake_hydrogens", _inp.onoff),
    "output": ("intervals", "output", lambda v: str(int(v))),
    "non_bond": ("intervals", "non_bond", lambda v: str(int(v))),
    "energy": ("intervals", "energy", lambda v: str(int(v))),
    "trajectory": ("intervals", "trajectory", lambda v: str(int(v))),
}
_FILES = {"energy_file": "energy", "trajectory_file": "trajectory", "final_file": "final"}


def _interval(text, key):
    v = _inp.get(text, "intervals", key)
    try:
        return int(v) if v is not None else 0
    except ValueError:
        return 0


class Engine:
    """A Q system in memory and the state of its dynamics.

    inp:     a qdyn input file (path), or its text (a string with a newline).
    workdir: where file names in the input resolve and output files go;
             default: the input file's folder (text: the current folder).
    """

    def __init__(self, inp, workdir=None):
        if isinstance(inp, os.PathLike) or (isinstance(inp, str) and "\n" not in inp):
            path = Path(inp).expanduser()
            text = path.read_text()
            default_dir = path.resolve().parent
        else:
            text = str(inp)
            default_dir = Path.cwd()
        self._workdir = Path(workdir).expanduser().resolve() if workdir else default_dir
        self._native = _native.NativeEngine(text, str(self._workdir))
        self._text = text if text.endswith("\n") else text + "\n"
        # Which output files the input names are written (update_config(energy_file="") etc.)
        self._write = {"energy": True, "trajectory": True, "final": True}
        self._runs = 0
        self.last_result = None

    @classmethod
    def from_inp(cls, path, workdir=None):
        return cls(Path(path), workdir)

    # ---- settings

    @property
    def input_text(self):
        """The qdyn input the next run() is equivalent to (with a restart file of the state)."""
        return self._text

    @property
    def workdir(self):
        return self._workdir

    @property
    def n_atoms(self):
        return self._native.n_atoms

    @property
    def n_states(self):
        return self._native.n_states

    @property
    def runs(self):
        """How many run() calls completed."""
        return self._runs

    @property
    def lambdas(self):
        rows = _inp.section_lines(self._text, "lambdas") or []
        return np.array([float(x) for x in " ".join(rows).split()][: self.n_states])

    @property
    def stepsize(self):
        return float(_inp.get(self._text, "MD", "stepsize") or 0.0)

    @property
    def temperature(self):
        return float(_inp.get(self._text, "MD", "temperature") or 0.0)

    @property
    def rest_scale(self):
        v = _inp.get(self._text, "MD", "rest_scale")
        return 1.0 if v is None else float(v)

    @property
    def foreign_lambdas(self):
        rows = _inp.section_lines(self._text, "foreign_lambdas") or []
        return np.array([float(x) for x in " ".join(rows).split()], dtype=np.float64)

    @property
    def foreign_rest(self):
        rows = _inp.section_lines(self._text, "foreign_rest") or []
        return np.array([float(x) for x in " ".join(rows).split()], dtype=np.float64)

    def copy(self):
        """An independent Engine sharing the same loaded system, input and current state."""
        eng = object.__new__(type(self))
        eng._workdir = self._workdir
        eng._native = self._native.clone_engine()
        eng._text = self._text
        eng._write = dict(self._write)
        eng._runs = self._runs
        eng.last_result = None
        return eng

    def get_setting(self, section, key):
        """The value of `key` in `[section]` of input_text (None if absent)."""
        return _inp.get(self._text, section, key)

    def update_config(self, *, lambdas: Sequence[float] = _KEEP,
                      foreign_lambdas: Sequence[float] = _KEEP,
                      foreign_rest: Sequence[float] = _KEEP,
                      energy_file=_KEEP, trajectory_file=_KEEP,
                      final_file=_KEEP, **settings):
        """Change settings for the next run(); those not passed keep their value.

        Settings: steps, stepsize, temperature, bath_coupling, seed, initial_temperature,
        rest_scale, shake_solvent, shake_solute, shake_hydrogens, output, non_bond, energy,
        trajectory (qdyn's [MD] and [intervals] keys), lambdas, foreign_lambdas, foreign_rest,
        and the output files energy_file, trajectory_file, final_file ("" or None: not written;
        energies are kept in memory whenever energy > 0). seed=None / initial_temperature=None /
        rest_scale=None remove the key; empty or None foreign_lambdas/foreign_rest remove the
        section (setting foreign_lambdas without foreign_rest clears [foreign_rest]).
        Everything is checked (the input is parsed) before the engine changes.
        For any other qdyn setting use set_input().
        """
        unknown = set(settings) - set(_SETTINGS)
        if unknown:
            raise TypeError(f"unknown settings {sorted(unknown)}; known: "
                            f"{sorted(_SETTINGS) + ['lambdas', 'foreign_lambdas', 'foreign_rest'] + sorted(_FILES)}")
        text = self._text
        write = dict(self._write)
        for name, value in settings.items():
            section, key, fmt = _SETTINGS[name]
            text = _inp.set_key(text, section, key, None if value is None else fmt(value))
        if lambdas is not _KEEP:
            values = [float(x) for x in lambdas]
            if len(values) != self.n_states:
                raise ValueError(f"expected {self.n_states} lambdas, got {len(values)}")
            text = _inp.set_section(text, "lambdas", [" ".join(_inp.real(x) for x in values)])
        if foreign_lambdas is not _KEEP:
            if foreign_lambdas is None or len(foreign_lambdas) == 0:
                text = _inp.remove_section(text, "foreign_lambdas")
                if foreign_rest is _KEEP:
                    text = _inp.remove_section(text, "foreign_rest")
            else:
                values = [float(x) for x in foreign_lambdas]
                text = _inp.set_section(text, "foreign_lambdas", [_inp.real(x) for x in values])
                if foreign_rest is _KEEP:
                    text = _inp.remove_section(text, "foreign_rest")
        if foreign_rest is not _KEEP:
            if foreign_rest is None or len(foreign_rest) == 0:
                text = _inp.remove_section(text, "foreign_rest")
            else:
                values = [float(x) for x in foreign_rest]
                text = _inp.set_section(text, "foreign_rest", [_inp.real(x) for x in values])
        for name, value in (("energy_file", energy_file), ("trajectory_file", trajectory_file),
                            ("final_file", final_file)):
            if value is _KEEP:
                continue
            key = _FILES[name]
            write[key] = bool(value)
            if value:
                text = _inp.set_key(text, "files", key, str(value))
        text = self._normalise(text)
        self._native.set_input(text)  # parses: raises before anything changes
        self._text, self._write = text, write

    def set_input(self, inp):
        """Replace the whole qdyn input (path or text); topology, FEP file and box stay."""
        if isinstance(inp, os.PathLike) or (isinstance(inp, str) and "\n" not in inp):
            inp = Path(inp).read_text()
        text = self._normalise(inp if inp.endswith("\n") else inp + "\n")
        self._native.set_input(text)
        self._text = text
        self._write = {"energy": True, "trajectory": True, "final": True}

    @staticmethod
    def _normalise(text):
        """Output file names that qdyn requires for an interval > 0, and none for 0."""
        for key in ("energy", "trajectory"):
            named = _inp.get(text, "files", key)
            if _interval(text, key) > 0:
                if named is None:
                    text = _inp.set_key(text, "files", key, _PLACEHOLDER[key])
            elif named is not None:
                text = _inp.set_key(text, "files", key, None)
        return text

    # ---- running

    def run(self, steps=None) -> RunResult:
        """Run (steps, or the input's steps) from the current state; returns the energies.

        After an error the engine is still at the state before this run().
        """
        if steps is not None:
            self.update_config(steps=steps)
        text = self._text
        write = {
            "energy": self._write["energy"] and _inp.get(text, "files", "energy") is not None
            and _inp.get(text, "files", "energy") != _PLACEHOLDER["energy"],
            "trajectory": self._write["trajectory"]
            and _inp.get(text, "files", "trajectory") not in (None, _PLACEHOLDER["trajectory"]),
            "final": self._write["final"],
        }
        d = self._native.run(write["energy"], write["trajectory"], write["final"])
        result = RunResult._from_native(d, self.stepsize)
        self._runs += 1
        self.last_result = result
        self._continue()
        return result

    def _continue(self):
        """After a run: later runs continue (seed and initial temperature are first-run only)."""
        text = self._text
        final = _inp.get(text, "files", "final") if self._write["final"] else None
        text = _inp.set_key(text, "files", "restart", final or _STATE_FILE)
        text = _inp.set_key(text, "MD", "random_seed", None)
        text = _inp.set_key(text, "MD", "initial_temperature", None)
        self._native.set_input(text)
        self._text = text

    def compute(self, istep=0) -> FrameEnergies:
        """Energies and forces of the current coordinates (Q's pot_energy at step istep),
        on the system the next run() would build. The state does not change."""
        return FrameEnergies._from_native(self._native.compute(istep), self.n_atoms)

    # ---- state

    def get_state(self):
        """{"coords", "velocities", "box", "theta_corr"} (QGPU's keys, plus box): copies.

        coords and velocities (n_atoms, 3) in Å and Å per Q time unit (as in restart
        files); box None or (lengths (3,), centre (3,)); theta_corr None or (n_shells,).
        """
        s = self._native.get_state()
        n = self.n_atoms
        box = s["box"]
        return {
            "coords": np.frombuffer(s["x"], "<f8").astype(np.float64).reshape(n, 3),
            "velocities": np.frombuffer(s["v"], "<f8").astype(np.float64).reshape(n, 3),
            "box": None if box is None else (np.array(box[0]), np.array(box[1])),
            "theta_corr": None if s["theta_corr"] is None else np.array(s["theta_corr"]),
        }

    def set_state(self, state):
        """Set any of coords, velocities, box, theta_corr (others keep their value)."""
        cur = self.get_state()
        cur.update({k: v for k, v in state.items()})
        unknown = set(state) - {"coords", "velocities", "box", "theta_corr"}
        if unknown:
            raise ValueError(f"unknown state keys {sorted(unknown)}")
        n = self.n_atoms

        def arr(a, what):
            a = np.asarray(a, dtype=np.float64)
            if a.shape not in ((n, 3), (3 * n,)):
                raise ValueError(f"{what} must have shape ({n}, 3), not {a.shape}")
            return np.ascontiguousarray(a, dtype="<f8").tobytes()

        box = cur["box"]
        if box is not None:
            box = ([float(x) for x in box[0]], [float(x) for x in box[1]])
        theta = cur["theta_corr"]
        if theta is not None:
            theta = [float(x) for x in np.asarray(theta, dtype=np.float64).ravel()]
        self._native.set_state(arr(cur["coords"], "coords"), arr(cur["velocities"], "velocities"),
                               box, theta)

    @property
    def positions(self):
        return self.get_state()["coords"]

    @positions.setter
    def positions(self, x):
        self.set_state({"coords": x})

    @property
    def velocities(self):
        return self.get_state()["velocities"]

    @velocities.setter
    def velocities(self, v):
        self.set_state({"velocities": v})

    @property
    def box(self):
        """None (sphere) or (lengths, centre)."""
        return self.get_state()["box"]

    @box.setter
    def box(self, b):
        self.set_state({"box": b})

    @property
    def theta_corr(self):
        return self.get_state()["theta_corr"]

    @theta_corr.setter
    def theta_corr(self, t):
        self.set_state({"theta_corr": t})

    def restart_bytes(self):
        """The current state as Q restart-file bytes."""
        return self._native.restart_bytes()

    def write_restart(self, path):
        """Write the current state as a Q restart file (relative paths: workdir)."""
        path = self._workdir / Path(path).expanduser()
        path.write_bytes(self._native.restart_bytes())
        return path

    def load_restart(self, path):
        """Replace the state with a Q restart file's (relative paths: workdir)."""
        path = self._workdir / Path(path).expanduser()
        self._native.load_restart(path.read_bytes())
