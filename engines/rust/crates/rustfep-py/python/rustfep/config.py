"""`rustfep.Config`: QGPU-compatible frozen configuration for `Engine`.

    config = rustfep.Config.from_inp("run.inp", steps=1000)
    engine = rustfep.Engine(config)

Unset fields (`None`) are filled in by rustFEP's own `.inp` parser (`_native.parse_inp`),
so `Config(...)` matches an `.inp` file with the same keys. G1/G2/G5 keys (Langevin,
HMR, REST2) are left to those items.
"""

from dataclasses import dataclass, field, fields
import os
from pathlib import Path

from . import _inp, _native
from .errors import InputError
from .restraints import RESTRAINT_SECTIONS, validate_restraints

_PLACEHOLDER_FINAL = "rustfep_state.re"
_PLACEHOLDER_ENERGY = "rustfep_memory.en"
_PLACEHOLDER_TRAJECTORY = "rustfep_memory.dcd"

# Settings fixed when the Engine is created (QGPU's Config.FIXED, without G1/G2/G5 keys).
FIXED = frozenset({
    "topology", "fep", "restart", "seed", "initial_temperature",
    "shell_radius", "exclude_bonded",
    "solute_solute", "solvent_solvent", "solute_solvent", "q_atom", "lrf", "lrf_cutoff",
    "radial_force", "polarisation", "polarisation_force", "charge_correction",
    "non_bond",
    "solute_constraint_algorithm", "solvent_constraint_algorithm",
})

# Config field -> (section, .inp key, kind)
# Note: Q6/rustFEP uses American spelling `polarization`/`polarization_force` in `.inp`.
_INP_KEYS = {
    "seed": ("MD", "random_seed", int),
    "initial_temperature": ("MD", "initial_temperature", float),
    "lrf": ("MD", "lrf", bool),
    "steps": ("MD", "steps", int),
    "stepsize": ("MD", "stepsize", float),
    "temperature": ("MD", "temperature", float),
    "bath_coupling": ("MD", "bath_coupling", float),
    "constrain_solvent": ("MD", "constrain_solvent", bool),
    "constrain_solute": ("MD", "constrain_solute", bool),
    "constrain_hydrogens": ("MD", "constrain_hydrogens", bool),
    "separate_scaling": ("MD", "separate_scaling", bool),
    "solute_solute": ("cut-offs", "solute_solute", float),
    "solvent_solvent": ("cut-offs", "solvent_solvent", float),
    "solute_solvent": ("cut-offs", "solute_solvent", float),
    "q_atom": ("cut-offs", "q_atom", float),
    "lrf_cutoff": ("cut-offs", "lrf", float),
    "shell_radius": ("sphere", "shell_radius", float),
    "exclude_bonded": ("sphere", "exclude_bonded", bool),
    "shell_force": ("sphere", "shell_force", float),
    "radial_force": ("solvent", "radial_force", float),
    "polarisation": ("solvent", "polarization", bool),
    "polarisation_force": ("solvent", "polarization_force", float),
    "charge_correction": ("solvent", "charge_correction", bool),
    "non_bond": ("intervals", "non_bond", int),
    "output": ("intervals", "output", int),
    "energy": ("intervals", "energy", int),
    "trajectory": ("intervals", "trajectory", int),
}

_ALGORITHMS = ("solute_constraint_algorithm", "solvent_constraint_algorithm")
_RESOLVED = (*_INP_KEYS, *_ALGORITHMS, "lambdas")
_DEFAULTED = tuple(n for n in _RESOLVED if n != "initial_temperature")
_DEV_KEY_NAMES = ("constrain_solvent", "constrain_solute", "constrain_hydrogens",
                  "solute_constraint_algorithm", "solvent_constraint_algorithm")


def _fmt(value, kind):
    if isinstance(value, str):
        return value
    if kind is bool:
        return _inp.onoff(value)
    if kind is int:
        return str(int(value))
    return _inp.real(value)


def _resolve_path(path_str, base_dir):
    if not path_str:
        return ""
    p = Path(path_str).expanduser()
    if not p.is_absolute() and base_dir is not None:
        p = Path(base_dir) / p
    return str(p.resolve())


def _parse_inp_exact(text):
    """Parse `text` via rustFEP's parser, preserving exact stepsize/bath_coupling literals."""
    try:
        values = _native.parse_inp(text)
    except ValueError as e:
        raise InputError(str(e)) from None
    raw_dt = _inp.get(text, "MD", "stepsize")
    if raw_dt is not None:
        values["stepsize"] = float(raw_dt.split()[0].replace("D", "E").replace("d", "e"))
    raw_tau = _inp.get(text, "MD", "bath_coupling")
    values["bath_coupling"] = (
        float(raw_tau.split()[0].replace("D", "E").replace("d", "e"))
        if raw_tau is not None
        else 10.0
    )
    return values


def _has_dev_keys_in_text(text):
    if not text:
        return False
    if (_inp.get(text, "MD", "constraint_rules") or "").strip().lower() == "dev":
        return True
    return any(
        _inp.get(text, "MD", k) is not None
        for k in ("constrain_solvent", "constrain_solute", "constrain_hydrogens",
                  "constraint_algorithm")
    )


@dataclass(frozen=True, kw_only=True)
class Config:
    """All settings of one Engine, matching QGPU's `Config` field names.

    Unset fields (`None`) are resolved by rustFEP's `.inp` parser.
    Unlike QGPU, `energy > 0` with `energy_file=""` is allowed: rustFEP keeps
    every energy frame in memory in `RunResult` without writing an `.en` file.
    """

    # ---- fixed: used when the Engine is created
    topology: str
    fep: str = ""
    restart: str = ""
    seed: int | None = None
    initial_temperature: float | None = None
    shell_radius: float | None = None
    exclude_bonded: bool | None = None
    solute_solute: float | None = None
    solvent_solvent: float | None = None
    solute_solvent: float | None = None
    q_atom: float | None = None
    lrf: bool | None = None
    lrf_cutoff: float | None = None
    radial_force: float | None = None
    polarisation: bool | None = None
    polarisation_force: float | None = None
    charge_correction: bool | None = None
    non_bond: int | None = None
    solute_constraint_algorithm: str | None = None
    solvent_constraint_algorithm: str | None = None

    # ---- changeable with Engine.update_config()
    steps: int | None = None
    stepsize: float | None = None
    temperature: float | None = None
    bath_coupling: float | None = None
    constrain_solvent: bool | None = None
    constrain_solute: bool | None = None
    constrain_hydrogens: bool | None = None
    separate_scaling: bool | None = None
    shell_force: float | None = None
    lambdas: tuple | None = None
    foreign_lambdas: tuple = ()
    seq_restraints: tuple = ()
    dist_restraints: tuple = ()
    ang_restraints: tuple = ()
    wall_restraints: tuple = ()
    pos_restraints: tuple = ()
    output: int | None = None
    energy: int | None = None
    trajectory: int | None = None
    energy_file: str = ""
    trajectory_file: str = ""
    final_file: str = ""
    trajectory_atoms: str = ""

    # Internal metadata carried from from_inp / Engine to preserve extra Q sections.
    _base_text: str | None = field(default=None, repr=False, compare=False)
    _workdir: str | None = field(default=None, repr=False, compare=False)
    _dev_constraints: bool | None = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        object.__setattr__(self, "topology", os.fspath(self.topology) if self.topology else "")
        object.__setattr__(self, "fep", os.fspath(self.fep) if self.fep else "")
        object.__setattr__(self, "restart", os.fspath(self.restart) if self.restart else "")
        object.__setattr__(self, "energy_file", os.fspath(self.energy_file) if self.energy_file else "")
        object.__setattr__(
            self, "trajectory_file", os.fspath(self.trajectory_file) if self.trajectory_file else ""
        )
        object.__setattr__(self, "final_file", os.fspath(self.final_file) if self.final_file else "")

        if self._dev_constraints is None:
            dev = _has_dev_keys_in_text(self._base_text) or any(
                getattr(self, k) is not None for k in _DEV_KEY_NAMES
            )
            object.__setattr__(self, "_dev_constraints", dev)

        if any(getattr(self, name) is None for name in _DEFAULTED):
            self._resolve()

        object.__setattr__(self, "lambdas", tuple(float(x) for x in self.lambdas))
        object.__setattr__(
            self, "foreign_lambdas", tuple(float(x) for x in self.foreign_lambdas)
        )
        for name in RESTRAINT_SECTIONS:
            object.__setattr__(self, name, validate_restraints(name, getattr(self, name)))

        if self.steps < 0:
            raise InputError("steps must be >= 0")
        if self.stepsize <= 0:
            raise InputError("stepsize must be > 0")
        if self.trajectory > 0 and not self.trajectory_file:
            raise InputError("trajectory > 0 needs trajectory_file (or set trajectory=0)")
        # Validate the fully resolved input through rustFEP's parser.
        try:
            _native.parse_inp(self._to_inp_text())
        except ValueError as e:
            raise InputError(str(e)) from None

    def _resolve(self):
        solute, solvent = self.solute_constraint_algorithm, self.solvent_constraint_algorithm
        if (solute is None) != (solvent is None):
            raise InputError(
                "Set solute_constraint_algorithm and solvent_constraint_algorithm "
                "together (one .inp key: constraint_algorithm <solute> <solvent>)."
            )
        text = self._to_inp_text(resolving=True)
        values = _parse_inp_exact(text)
        for name in _RESOLVED:
            if getattr(self, name) is None:
                object.__setattr__(self, name, values[name])

    def _to_inp_text(self, *, resolving=False):
        """Render this Config to a qdyn `.inp` string."""
        text = self._base_text if self._base_text is not None else ""
        use_dev = bool(self._dev_constraints) or (
            self.solute_constraint_algorithm not in (None, "shake")
            or self.solvent_constraint_algorithm not in (None, "shake")
        )
        has_solvent_section = (
            self._base_text is not None
            and (
                _inp.section_lines(self._base_text, "solvent") is not None
                or _inp.section_lines(self._base_text, "water") is not None
            )
        )
        solvent_nondefault = (
            (self.radial_force is not None and self.radial_force != -1.0)
            or (self.polarisation is not None and not self.polarisation)
            or (self.polarisation_force is not None and self.polarisation_force != -1.0)
            or (self.charge_correction is not None and not self.charge_correction)
        )

        # Scalar keys.
        for name, (section, key, kind) in _INP_KEYS.items():
            val = getattr(self, name)
            if name in ("constrain_solvent", "constrain_solute", "constrain_hydrogens"):
                part = name.split("_", 1)[1]
                if val is None:
                    continue
                if use_dev:
                    text = _inp.set_key(text, "MD", f"shake_{part}", None)
                    text = _inp.set_key(text, "MD", f"constrain_{part}", _fmt(val, bool))
                else:
                    text = _inp.set_key(text, "MD", f"constrain_{part}", None)
                    text = _inp.set_key(text, "MD", f"shake_{part}", _fmt(val, bool))
                continue
            if name == "seed":
                if val is None or (self.initial_temperature is None and val == 0):
                    text = _inp.set_key(text, "MD", "random_seed", None)
                else:
                    text = _inp.set_key(text, "MD", "random_seed", _fmt(val, int))
                continue
            if name == "initial_temperature":
                text = _inp.set_key(
                    text, "MD", "initial_temperature",
                    None if val is None else _fmt(val, float),
                )
                continue
            if name == "lrf_cutoff":
                if val is not None and self.lrf:
                    text = _inp.set_key(text, "cut-offs", "lrf", _fmt(val, float))
                continue
            if section == "solvent" and not (has_solvent_section or solvent_nondefault):
                continue
            if val is not None:
                text = _inp.set_key(text, section, key, _fmt(val, kind))

        if use_dev and self.solute_constraint_algorithm is not None:
            text = _inp.set_key(
                text, "MD", "constraint_algorithm",
                f"{self.solute_constraint_algorithm} {self.solvent_constraint_algorithm}",
            )

        # [files]
        if self.topology:
            text = _inp.set_key(text, "files", "topology", self.topology)
        text = _inp.set_key(text, "files", "fep", self.fep or None)
        text = _inp.set_key(text, "files", "restart", self.restart or None)
        text = _inp.set_key(text, "files", "final", self.final_file or _PLACEHOLDER_FINAL)

        en_interval = self.energy or 0
        if en_interval > 0:
            text = _inp.set_key(text, "files", "energy", self.energy_file or _PLACEHOLDER_ENERGY)
        else:
            text = _inp.set_key(text, "files", "energy", None)

        trj_interval = self.trajectory or 0
        if trj_interval > 0:
            trj = self.trajectory_file or (_PLACEHOLDER_TRAJECTORY if resolving else "")
            text = _inp.set_key(text, "files", "trajectory", trj or None)
        else:
            text = _inp.set_key(text, "files", "trajectory", None)

        # [trajectory_atoms]
        if self.trajectory_atoms:
            lines = [ln.strip() for ln in str(self.trajectory_atoms).splitlines() if ln.strip()]
            text = _inp.set_section(text, "trajectory_atoms", lines)
        elif not resolving:
            text = _inp.remove_section(text, "trajectory_atoms")

        # [lambdas]
        if self.lambdas:
            text = _inp.set_section(
                text, "lambdas", [" ".join(_inp.real(float(x)) for x in self.lambdas)]
            )
        elif self.lambdas is not None and not self.fep:
            text = _inp.remove_section(text, "lambdas")

        # [foreign_lambdas]
        if self.foreign_lambdas:
            text = _inp.set_section(
                text, "foreign_lambdas", [_inp.real(float(x)) for x in self.foreign_lambdas]
            )
        else:
            text = _inp.remove_section(text, "foreign_lambdas")

        # Restraint sections.
        for name, (section, _) in RESTRAINT_SECTIONS.items():
            items = getattr(self, name)
            if items:
                text = _inp.set_section(text, section, [r._inp_line() for r in items])
            elif not resolving:
                # Preserve text-based distance restraints from _base_text if untouched.
                if name == "dist_restraints" and self._base_text is not None:
                    existing = _inp.section_lines(self._base_text, section) or []
                    if any(":" in ln for ln in existing):
                        continue
                text = _inp.remove_section(text, section)

        return text if text.endswith("\n") else text + "\n"

    @classmethod
    def from_inp(cls, path, **overrides):
        """Read a Q `.inp` file; `overrides` replace values from the file.

        Relative paths in `[files]` are resolved against the file's folder.
        """
        p = Path(path).expanduser().resolve()
        if not p.is_file():
            raise InputError(f"Input file does not exist: {p}")
        text = p.read_text()
        return cls._from_text(text, p.parent, resolve_paths=True, overrides=overrides)

    @classmethod
    def _from_text(cls, text, workdir=None, *, resolve_paths=False, write=None, overrides=None):
        values = _parse_inp_exact(text)
        if write is not None:
            if not write.get("energy", True) or values["energy_file"] == _PLACEHOLDER_ENERGY:
                values["energy_file"] = ""
            if not write.get("trajectory", True) or values["trajectory_file"] == _PLACEHOLDER_TRAJECTORY:
                values["trajectory_file"] = ""
            if not write.get("final", True) or values["final_file"] == _PLACEHOLDER_FINAL:
                values["final_file"] = ""
        if resolve_paths and workdir is not None:
            for k in ("topology", "fep", "restart", "energy_file", "trajectory_file", "final_file"):
                values[k] = _resolve_path(values[k], workdir)
        for name, (_, rcls) in RESTRAINT_SECTIONS.items():
            values[name] = tuple(rcls(*row) for row in values[name])
        values["lambdas"] = tuple(values["lambdas"])
        values["foreign_lambdas"] = tuple(values["foreign_lambdas"])
        if overrides:
            if "energy" in overrides and overrides["energy"] == 0 and "energy_file" not in overrides:
                values["energy_file"] = ""
            if (
                "trajectory" in overrides
                and overrides["trajectory"] == 0
                and "trajectory_file" not in overrides
            ):
                values["trajectory_file"] = ""
            values.update(overrides)
        dev = _has_dev_keys_in_text(text) or bool(
            overrides and any(k in _DEV_KEY_NAMES for k in overrides)
        )
        return cls(
            **values,
            _base_text=text,
            _workdir=str(workdir) if workdir is not None else None,
            _dev_constraints=dev,
        )


_FIELDS = frozenset(f.name for f in fields(Config) if not f.name.startswith("_"))
assert FIXED <= _FIELDS and set(_RESOLVED) <= _FIELDS
