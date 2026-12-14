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
import warnings
from pathlib import Path

import numpy as np

from . import _inp, _native
from .config import Config, _has_dev_keys_in_text, format_inp_path
from .energy import FrameEnergies, RunResult
from .errors import InputError, QgpuError, _wrap_runtime
from .restraints import RESTRAINT_SECTIONS, validate_restraints

_PLACEHOLDER = {"energy": "rustfep_memory.en", "trajectory": "rustfep_memory.dcd"}
_STATE_FILE = "rustfep_state.re"


class _Keep:
    def __repr__(self):
        return "<keep>"


_KEEP = _Keep()

# update_config() parameter -> (section, key, formatter)
_SETTINGS = {
    "steps": ("MD", "steps", _inp.integer),
    "stepsize": ("MD", "stepsize", _inp.real),
    "temperature": ("MD", "temperature", _inp.real),
    "thermostat": ("MD", "thermostat", lambda v: str(v).strip().lower()),
    "bath_coupling": ("MD", "bath_coupling", _inp.real),
    "langevin_friction": ("MD", "langevin_friction", _inp.real),
    "langevin_seed": ("MD", "langevin_seed", _inp.integer),
    "seed": ("MD", "random_seed", _inp.integer),
    "initial_temperature": ("MD", "initial_temperature", _inp.real),
    "rest_scale": ("MD", "rest_scale", _inp.real),
    "shake_solvent": ("MD", "shake_solvent", _inp.onoff),
    "shake_solute": ("MD", "shake_solute", _inp.onoff),
    "shake_hydrogens": ("MD", "shake_hydrogens", _inp.onoff),
    "hmr": ("MD", "hmr", _inp.onoff),
    "hmr_target_mass": ("MD", "hmr_target_mass", _inp.real),
    "constrain_solvent": ("MD", "constrain_solvent", _inp.onoff),
    "constrain_solute": ("MD", "constrain_solute", _inp.onoff),
    "constrain_hydrogens": ("MD", "constrain_hydrogens", _inp.onoff),
    "separate_scaling": ("MD", "separate_scaling", _inp.onoff),
    "shell_force": ("sphere", "shell_force", _inp.real),
    "output": ("intervals", "output", _inp.integer),
    "non_bond": ("intervals", "non_bond", _inp.integer),
    "energy": ("intervals", "energy", _inp.integer),
    "trajectory": ("intervals", "trajectory", _inp.integer),
}
_CONSTRAINT_PARTS = ("solvent", "solute", "hydrogens")
_FILES = {"energy_file": "energy", "trajectory_file": "trajectory", "final_file": "final"}


def _interval(text, key):
    v = _inp.get(text, "intervals", key)
    try:
        return int(v) if v is not None else 0
    except ValueError:
        return 0


class Engine:
    """A Q system in memory and the state of its dynamics.

    inp:       a `Config`, a qdyn input file (path), or its text (a string with a newline).
    workdir:   where file names in the input resolve and output files go;
               default: the input file's folder (text: the current folder).
    device:    accepted for QGPU API compatibility (ignored on CPU/Metal).
    precision: must be `"double"` (rustFEP computes in f64).
    """

    def __init__(self, inp, workdir=None, *, device=0, precision="double", log=None):
        if precision != "double":
            raise InputError(
                f"unsupported precision {precision!r}: rustFEP computes in f64 ('double') only"
            )
        self._precision = "double"
        _ = device
        self._log_file = Path(log).expanduser() if log is not None else None
        if self._log_file is not None:
            self._log_file.parent.mkdir(parents=True, exist_ok=True)
            self._log_file.write_text("")
        self._last_log = ""
        if isinstance(inp, Config):
            if inp._memory_restart and not inp.restart and inp.initial_temperature is None:
                raise InputError("snapshot has in-memory state only; supply a restart file")
            default_dir = inp._effective_workdir()
            self._workdir = Path(workdir).expanduser().resolve() if workdir else default_dir
            text = inp._to_inp_text(workdir=self._workdir)
            write = {
                "energy": bool(inp.energy_file),
                "trajectory": bool(inp.trajectory_file),
                "final": bool(inp.final_file),
            }
        elif isinstance(inp, os.PathLike) or (isinstance(inp, str) and "\n" not in inp):
            path = Path(inp).expanduser()
            if not path.is_file():
                raise InputError(f"Input file does not exist: {path}")
            text = path.read_text()
            default_dir = path.resolve().parent
            self._workdir = Path(workdir).expanduser().resolve() if workdir else default_dir
            write = {"energy": True, "trajectory": True, "final": True}
        else:
            text = str(inp)
            default_dir = Path.cwd()
            self._workdir = Path(workdir).expanduser().resolve() if workdir else default_dir
            write = {"energy": True, "trajectory": True, "final": True}
        try:
            self._native = _native.NativeEngine(text, str(self._workdir))
        except ValueError as e:
            raise InputError(str(e)) from None
        self._text = text if text.endswith("\n") else text + "\n"
        # Which output files the input names are written (update_config(energy_file="") etc.)
        self._write = write
        self._memory_restart = False
        self._runs = 0
        self.last_result = None

    @classmethod
    def from_inp(cls, path, workdir=None, *, device=0, precision="double", log=None):
        return cls(Path(path), workdir, device=device, precision=precision, log=log)

    def _require_open(self):
        if self._native is None:
            raise QgpuError("engine is closed")

    def close(self):
        """Release the native engine (idempotent; QGPU AsyncEngine compatibility)."""
        self._native = None

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self.close()

    # ---- settings

    @property
    def config(self) -> Config:
        """Current settings as a frozen `Config` (QGPU-compatible snapshot)."""
        return Config._from_text(
            self._text, self._workdir, write=self._write, resolve_paths=True,
            memory_restart=self._memory_restart,
        )

    @property
    def precision(self) -> str:
        return self._precision

    @property
    def input_text(self):
        """The qdyn input the next run() is equivalent to (with a restart file of the state)."""
        return self._text

    @property
    def workdir(self):
        return self._workdir

    @property
    def n_atoms(self):
        self._require_open()
        return self._native.n_atoms

    @property
    def n_states(self):
        self._require_open()
        return self._native.n_states

    @property
    def runs(self):
        """How many run() calls completed."""
        return self._runs

    @property
    def log(self) -> str:
        """The run log of the most recent run() (empty string before the first run)."""
        return self._last_log

    @property
    def lambdas(self):
        return np.array(_native.parse_inp(self._text)["lambdas"], dtype=np.float64)

    @property
    def stepsize(self):
        step = _inp.get(self._text, "MD", "stepsize") or "0"
        return float(step.split()[0].replace("d", "e").replace("D", "E"))

    @property
    def temperature(self):
        return float(_native.parse_inp(self._text)["temperature"])

    @property
    def rest_scale(self):
        return float(_native.parse_inp(self._text)["rest_scale"])

    @property
    def foreign_lambdas(self):
        return np.array(_native.parse_inp(self._text)["foreign_lambdas"], dtype=np.float64)

    @property
    def foreign_rest(self):
        return np.array(_native.parse_inp(self._text)["foreign_rest"], dtype=np.float64)

    def copy(self):
        """An independent Engine sharing the same loaded system, input and current state."""
        self._require_open()
        eng = object.__new__(type(self))
        eng._precision = self._precision
        eng._log_file = None
        eng._last_log = self._last_log
        eng._workdir = self._workdir
        eng._native = self._native.clone_engine()
        eng._text = self._text
        eng._write = dict(self._write)
        eng._memory_restart = self._memory_restart
        eng._runs = self._runs
        eng.last_result = None
        return eng

    def get_setting(self, section, key):
        """The value of `key` in `[section]` of input_text (None if absent)."""
        return _inp.get(self._text, section, key)

    def update_config(
        self,
        *,
        # [MD] (QGPU changeable fields listed explicitly for signature parity)
        steps=_KEEP,
        stepsize=_KEEP,
        temperature=_KEEP,
        thermostat=_KEEP,
        bath_coupling=_KEEP,
        langevin_friction=_KEEP,
        langevin_seed=_KEEP,
        constrain_solvent=_KEEP,
        constrain_solute=_KEEP,
        constrain_hydrogens=_KEEP,
        separate_scaling=_KEEP,
        # [sphere]
        shell_force=_KEEP,
        # [lambdas], [foreign_lambdas], REST2
        lambdas: Sequence[float] = _KEEP,
        foreign_lambdas: Sequence[float] = _KEEP,
        rest_scale=_KEEP,
        foreign_rest: Sequence[float] = _KEEP,
        # restraints
        seq_restraints=_KEEP,
        dist_restraints=_KEEP,
        ang_restraints=_KEEP,
        wall_restraints=_KEEP,
        pos_restraints=_KEEP,
        # [intervals]
        output=_KEEP,
        energy=_KEEP,
        trajectory=_KEEP,
        # [files]
        energy_file=_KEEP,
        trajectory_file=_KEEP,
        final_file=_KEEP,
        trajectory_atoms=_KEEP,
        **settings,
    ):
        """Change settings for the next run(); those not passed keep their value.

        Settings: steps, stepsize, temperature, thermostat, bath_coupling, langevin_friction,
        langevin_seed, seed, initial_temperature, rest_scale, shake_solvent, shake_solute,
        shake_hydrogens, constrain_solvent, constrain_solute, constrain_hydrogens,
        separate_scaling, shell_force, hmr, hmr_target_mass, output, non_bond, energy,
        trajectory, lambdas, foreign_lambdas, foreign_rest, trajectory_atoms, seq_restraints,
        dist_restraints, ang_restraints, wall_restraints, pos_restraints, and the output
        files energy_file, trajectory_file, final_file ("" or None: not written; energies
        are kept in memory whenever energy > 0). Setting a key to None removes it; empty or
        None foreign_lambdas/foreign_rest remove the section (setting foreign_lambdas
        without foreign_rest clears [foreign_rest]). Everything is checked (the input is
        parsed) before the engine changes. For any other qdyn setting use set_input().
        """
        self._require_open()
        explicit_scalars = {
            "steps": steps,
            "stepsize": stepsize,
            "temperature": temperature,
            "thermostat": thermostat,
            "bath_coupling": bath_coupling,
            "langevin_friction": langevin_friction,
            "langevin_seed": langevin_seed,
            "constrain_solvent": constrain_solvent,
            "constrain_solute": constrain_solute,
            "constrain_hydrogens": constrain_hydrogens,
            "separate_scaling": separate_scaling,
            "shell_force": shell_force,
            "rest_scale": rest_scale,
            "output": output,
            "energy": energy,
            "trajectory": trajectory,
        }
        for name, value in explicit_scalars.items():
            if value is not _KEEP:
                settings[name] = value
        unknown = set(settings) - set(_SETTINGS)
        if unknown:
            known = sorted(
                set(_SETTINGS)
                | set(_FILES)
                | set(RESTRAINT_SECTIONS)
                | {"lambdas", "foreign_lambdas", "foreign_rest", "trajectory_atoms"}
            )
            raise TypeError(f"unknown settings {sorted(unknown)}; known: {known}")
        for part in _CONSTRAINT_PARTS:
            if f"constrain_{part}" in settings and f"shake_{part}" in settings:
                raise InputError(f"specify only constrain_{part}, not also shake_{part}")
        text = self._text
        write = dict(self._write)
        dev = _has_dev_keys_in_text(text)
        if dev and any(k.startswith(("constrain_", "shake_")) for k in settings):
            # Spelling alone affects BOTH the rules and default solvers in Q.
            cfg = _native.parse_inp(text)
            methods = f"{cfg['solute_constraint_algorithm']} {cfg['solvent_constraint_algorithm']}"
            text = _inp.set_key(text, "MD", "constraint-algorithm", None)
            text = _inp.set_key(text, "MD", "constraint_algorithm", methods)
        for name, value in settings.items():
            section, key, fmt = _SETTINGS[name]
            if name.startswith(("constrain_", "shake_")):
                part = name.split("_", 1)[1]
                key = f"constrain_{part}" if dev else f"shake_{part}"
                other = f"shake_{part}" if dev else f"constrain_{part}"
                text = _inp.set_key(text, section, other, None)
                text = _inp.set_key(text, section, other.replace("_", "-"), None)
            if "_" in key:
                text = _inp.set_key(text, section, key.replace("_", "-"), None)
            try:
                formatted = None if value is None else fmt(value)
            except (TypeError, ValueError, OverflowError) as e:
                raise InputError(f"invalid {name}: {value!r}") from e
            text = _inp.set_key(text, section, key, formatted)
        if "seed" in settings or "initial_temperature" in settings:
            seed = int(settings.get("seed") or 0)
            if seed < 0:
                raise InputError("a new seed must be positive")
            if all(_inp.get(text, "MD", key) is None
                   for key in ("initial_temperature", "initial-temperature")):
                if seed > 0:
                    raise InputError("a new seed requires initial_temperature for the velocity draw")
                text = _inp.set_key(text, "MD", "random_seed", None)
                text = _inp.set_key(text, "MD", "random-seed", None)
        if lambdas is not _KEEP:
            values = _inp.real_vector(lambdas, "lambdas")
            if len(values) != self.n_states:
                raise InputError(f"expected {self.n_states} lambdas, got {len(values)}")
            text = _inp.set_section(text, "lambdas", [" ".join(_inp.real(x) for x in values)])
        if foreign_lambdas is not _KEEP and foreign_rest is _KEEP:
            # Changing targets resets all target scales to one.
            foreign_rest = ()
        for section, values in (("foreign_lambdas", foreign_lambdas),
                                ("foreign_rest", foreign_rest)):
            if values is _KEEP:
                continue
            text = _inp.remove_section(text, section.replace("_", "-"))
            vector = () if values is None else _inp.real_vector(values, section)
            text = (_inp.set_section(text, section, [_inp.real(v) for v in vector])
                    if vector else _inp.remove_section(text, section))
        if trajectory_atoms is not _KEEP:
            text = _inp.remove_section(text, "trajectory-atoms")
            lines = _inp.mask_rows(trajectory_atoms)
            text = (
                _inp.set_section(text, "trajectory_atoms", lines)
                if lines else _inp.remove_section(text, "trajectory_atoms")
            )
        restraint_updates = (
            ("seq_restraints", seq_restraints),
            ("dist_restraints", dist_restraints),
            ("ang_restraints", ang_restraints),
            ("wall_restraints", wall_restraints),
            ("pos_restraints", pos_restraints),
        )
        for name, value in restraint_updates:
            if value is _KEEP:
                continue
            section, _ = RESTRAINT_SECTIONS[name]
            text = _inp.remove_section(text, section.replace("_", "-"))
            if not value:
                text = _inp.remove_section(text, section)
            else:
                items = validate_restraints(name, value)
                text = _inp.set_section(text, section, [r._inp_line() for r in items])
        for name, value in (("energy_file", energy_file), ("trajectory_file", trajectory_file),
                            ("final_file", final_file)):
            if value is _KEEP:
                continue
            key = _FILES[name]
            write[key] = bool(value)
            if value:
                formatted = format_inp_path(os.fspath(value), self._workdir, key)
                text = _inp.set_key(text, "files", key, formatted)
            elif key != "final":
                text = _inp.set_key(text, "files", key, None)
        text = self._normalise(text)
        try:
            self._native.set_input(text)  # parses: raises before anything changes
        except ValueError as e:
            raise InputError(str(e)) from None
        self._text, self._write = text, write

    def set_input(self, inp):
        """Replace the whole qdyn input (path or text); topology, FEP file and box stay."""
        self._require_open()
        if isinstance(inp, os.PathLike) or (isinstance(inp, str) and "\n" not in inp):
            p = Path(inp).expanduser()
            if not p.is_file():
                raise InputError(f"Input file does not exist: {p}")
            inp = p.read_text()
        text = self._normalise(inp if inp.endswith("\n") else inp + "\n")
        try:
            self._native.set_input(text)
            parsed = _native.parse_inp(text)
        except ValueError as e:
            raise InputError(str(e)) from None
        # Replacing settings doesn't load a restart. In particular, editing
        # input_text must not turn a private marker into a file to read or write.
        self._memory_restart = (
            self._memory_restart and parsed["restart"] == _STATE_FILE
        )
        self._text = text
        self._write = {
            "energy": parsed["energy_file"] not in ("", _PLACEHOLDER["energy"]),
            "trajectory": parsed["trajectory_file"] not in ("", _PLACEHOLDER["trajectory"]),
            "final": parsed["final_file"] not in ("", _STATE_FILE),
        }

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
        self._require_open()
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
        if write["energy"] and _interval(text, "energy") > 0 and self._native.has_rest:
            warnings.warn(
                "REST2 scales cannot be stored in .en files. No energy file will be written; "
                "use RunResult.append_csv() to save the energy table.",
                RuntimeWarning, stacklevel=2,
            )
        try:
            d = self._native.run(write["energy"], write["trajectory"], write["final"])
        except ValueError as e:
            raise InputError(str(e)) from None
        except RuntimeError as e:
            raise _wrap_runtime(e) from None
        result = RunResult._from_native(d, self.stepsize)
        self._runs += 1
        self.last_result = result
        self._last_log = result.log
        if self._log_file is not None:
            with self._log_file.open("a") as fh:
                fh.write(result.log)
        self._continue()
        return result

    def _continue(self, *, supplied=False):
        """Use current velocities, not a Maxwell draw, for the next run."""
        text = self._text
        final = None if supplied or not self._write["final"] else _inp.get(text, "files", "final")
        text = _inp.set_key(text, "files", "restart", final or _STATE_FILE)
        text = _inp.set_key(text, "MD", "random_seed", None)
        text = _inp.set_key(text, "MD", "random-seed", None)
        text = _inp.set_key(text, "MD", "initial_temperature", None)
        text = _inp.set_key(text, "MD", "initial-temperature", None)
        try:
            self._native.set_input(text)
        except ValueError as e:
            raise InputError(str(e)) from None
        self._text = text
        self._memory_restart = not final

    def compute(self, istep=0) -> FrameEnergies:
        """Energies and forces of the current coordinates (Q's pot_energy at step istep),
        on the system the next run() would build. The state does not change."""
        self._require_open()
        try:
            d = self._native.compute(istep)
        except ValueError as e:
            raise InputError(str(e)) from None
        except RuntimeError as e:
            raise _wrap_runtime(e) from None
        return FrameEnergies._from_native(d, self.n_atoms)

    def inspect_system(self):
        """Read-only inspection of masses, HMR report, atoms and active constraints."""
        self._require_open()
        try:
            d = self._native.inspect_system()
        except ValueError as e:
            raise InputError(str(e)) from None
        except RuntimeError as e:
            raise _wrap_runtime(e) from None
        return {
            "n_atoms": d["n_atoms"],
            "n_solute": d["n_solute"],
            "raw_masses": np.frombuffer(d["raw_masses"], "<f8").astype(np.float64),
            "masses": np.frombuffer(d["masses"], "<f8").astype(np.float64),
            "heavy": list(d["heavy"]),
            "excluded": list(d["excluded"]),
            "shell": list(d["shell"]),
            "atom_type_codes": list(d["atom_type_codes"]),
            "atom_types": list(d["atom_types"]),
            "residues": list(d["residues"]),
            "solute_bonds": list(d["solute_bonds"]),
            "q_atoms": list(d["q_atoms"]),
            "q_softcore": d["q_softcore"],
            "q_state_types": list(d["q_state_types"]),
            "fep_bonds": list(d["fep_bonds"]),
            "hmr_report": d["hmr_report"],
            "lincs_constraints": list(d["lincs_constraints"]),
            "shake_constraints": list(d["shake_constraints"]),
            "settle_constraints": d["settle_constraints"],
        }

    # ---- state

    def get_state(self):
        """{"coords", "velocities", "box", "theta_corr"} (QGPU's keys, plus box): copies.

        coords and velocities (n_atoms, 3) in Å and Å per Q time unit (as in restart
        files); box None or (lengths (3,), centre (3,)); theta_corr None or (n_shells,).
        """
        self._require_open()
        s = self._native.get_state()
        n = self.n_atoms
        box = s["box"]
        return {
            "coords": np.frombuffer(s["x"], "<f8").astype(np.float64).reshape(n, 3),
            "velocities": np.frombuffer(s["v"], "<f8").astype(np.float64).reshape(n, 3),
            "box": None if box is None else (np.array(box[0]), np.array(box[1])),
            "theta_corr": None if s["theta_corr"] is None else np.array(s["theta_corr"]),
        }

    def coordinates(self, atoms=None):
        """Coordinates of `atoms` (0-based indices, or all atoms if None), (n, 3) float32."""
        coords = np.asarray(self.get_state()["coords"])
        if atoms is None:
            return coords.astype(np.float32)
        return coords[np.asarray(atoms, dtype=np.int64)].astype(np.float32)

    def set_state(self, state):
        """Set any of coords, velocities, box, theta_corr (others keep their value)."""
        self._require_open()
        cur = self.get_state()
        cur.update({k: v for k, v in state.items()})
        unknown = set(state) - {"coords", "velocities", "box", "theta_corr"}
        if unknown:
            raise InputError(f"unknown state keys {sorted(unknown)}")
        n = self.n_atoms

        def arr(a, what):
            try:
                a = np.asarray(a, dtype=np.float64)
            except (TypeError, ValueError, OverflowError) as e:
                raise InputError(f"invalid {what}") from e
            if a.shape not in ((n, 3), (3 * n,)):
                raise InputError(f"{what} must have shape ({n}, 3), not {a.shape}")
            if not np.isfinite(a).all():
                raise InputError(f"{what} must be finite")
            return np.ascontiguousarray(a, dtype="<f8").tobytes()

        box = cur["box"]
        if box is not None:
            try:
                data = np.asarray(box, dtype=np.float64)
            except (TypeError, ValueError, OverflowError) as e:
                raise InputError("invalid box: expected (lengths, centre)") from e
            if data.shape != (2, 3) or not np.isfinite(data).all() or (data[0] <= 0).any():
                raise InputError("box needs three positive lengths and three finite centre coordinates")
            box = (data[0].tolist(), data[1].tolist())
        theta = cur["theta_corr"]
        if theta is not None:
            try:
                vector = np.asarray(theta, dtype=np.float64)
            except (TypeError, ValueError, OverflowError) as e:
                raise InputError("invalid theta_corr") from e
            if not np.isfinite(vector).all():
                raise InputError("theta_corr must be finite")
            theta = vector.ravel().tolist()
            if not theta and self._native.n_shells == 0:
                theta = None
        try:
            self._native.set_state(
                arr(cur["coords"], "coords"),
                arr(cur["velocities"], "velocities"),
                box,
                theta,
            )
        except ValueError as e:
            raise InputError(str(e)) from None

        if "velocities" in state:
            self._continue(supplied=True)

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
        self._require_open()
        return self._native.restart_bytes()

    def write_restart(self, path):
        """Write the current state as a Q restart file (relative paths: workdir)."""
        self._require_open()
        path = self._workdir / Path(path).expanduser()
        path.write_bytes(self._native.restart_bytes())
        return path

    def load_restart(self, path):
        """Replace the state with a Q restart file's (relative paths: workdir)."""
        self._require_open()
        path = self._workdir / Path(path).expanduser()
        if not path.is_file():
            raise InputError(f"restart file does not exist: {path}")
        try:
            self._native.load_restart(path.read_bytes())
        except ValueError as e:
            raise InputError(str(e)) from None
        self._continue(supplied=True)
