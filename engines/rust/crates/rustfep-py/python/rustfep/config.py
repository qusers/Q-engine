"""`rustfep.Config`: QGPU-compatible frozen configuration for `Engine`.

    config = rustfep.Config.from_inp("run.inp", steps=1000)
    engine = rustfep.Engine(config)

Unset fields (`None`) are filled in by rustFEP's own `.inp` parser (`_native.parse_inp`),
using QGPU's constraint defaults for directly constructed configurations.
"""

from dataclasses import dataclass, field, fields
import os
from pathlib import Path

from . import _inp, _native
from .errors import InputError
from .restraints import RESTRAINT_SECTIONS, validate_restraints

MAX_INP_PATH_LEN = 80

_PLACEHOLDER_TOPOLOGY = "rustfep_top.top"
_PLACEHOLDER_FEP = "rustfep_fep.fep"
_PLACEHOLDER_RESTART = "rustfep_restart.re"
_PLACEHOLDER_FINAL = "rustfep_state.re"
_PLACEHOLDER_ENERGY = "rustfep_memory.en"
_PLACEHOLDER_TRAJECTORY = "rustfep_memory.dcd"

# QGPU's Config.FIXED. rustFEP also supports changing the HMR settings.
FIXED = frozenset({
    "topology", "fep", "restart", "seed", "initial_temperature",
    "shell_radius", "exclude_bonded",
    "solute_solute", "solvent_solvent", "solute_solvent", "q_atom", "lrf", "lrf_cutoff",
    "radial_force", "polarisation", "polarisation_force", "charge_correction",
    "non_bond", "hmr", "hmr_target_mass",
    "solute_constraint_algorithm", "solvent_constraint_algorithm",
})

# Config field -> (section, .inp key, kind)
# Note: Q6/rustFEP uses American spelling `polarization`/`polarization_force` in `.inp`.
_INP_KEYS = {
    "seed": ("MD", "random_seed", int),
    "initial_temperature": ("MD", "initial_temperature", float),
    "lrf": ("MD", "lrf", bool),
    "hmr": ("MD", "hmr", bool),
    "hmr_target_mass": ("MD", "hmr_target_mass", float),
    "steps": ("MD", "steps", int),
    "stepsize": ("MD", "stepsize", float),
    "temperature": ("MD", "temperature", float),
    "thermostat": ("MD", "thermostat", str),
    "bath_coupling": ("MD", "bath_coupling", float),
    "langevin_friction": ("MD", "langevin_friction", float),
    "langevin_seed": ("MD", "langevin_seed", int),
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


def _fmt(value, kind):
    if kind is bool:
        return _inp.onoff(value)
    if kind is int:
        return _inp.integer(value)
    if kind is str:
        return str(value).strip().lower()
    return _inp.real(value)


def _resolve_path(path_str, base_dir):
    if not path_str:
        return ""
    p = Path(path_str).expanduser()
    if not p.is_absolute() and base_dir is not None:
        p = Path(base_dir) / p
    return str(p.parent.resolve() / p.name)


def _try_format_inp_path(path_str, workdir):
    """Format a `[files]` value relative to `workdir` when possible, without raising."""
    if not path_str:
        return ""
    raw = os.fspath(path_str)
    p = Path(raw).expanduser()
    if not p.is_absolute() or workdir is None:
        return raw
    wd_raw = Path(workdir).expanduser()
    wd_res = wd_raw.resolve()
    p_res = p.parent.resolve() / p.name
    if p_res.is_relative_to(wd_res):
        return os.fspath(p_res.relative_to(wd_res))
    if wd_raw.is_absolute() and p.is_relative_to(wd_raw):
        return os.fspath(p.relative_to(wd_raw))
    if len(raw) > MAX_INP_PATH_LEN:
        try:
            rel = os.path.relpath(p_res, wd_res)
        except ValueError:
            rel = None
        if rel is not None and len(rel) < len(raw):
            return rel
    return raw


def format_inp_path(path_str, workdir, key):
    """Format a `[files]` value for qdyn `.inp` text and enforce Q's 80-char limit.

    Absolute paths under `workdir` are written relative to `workdir`. Absolute
    paths outside `workdir` that exceed 80 characters are shortened with
    `os.path.relpath` when that helps. Raises `InputError` if the result still
    exceeds Q's 80-character file-name limit (`prmfile.f90::get_strings`).
    """
    candidate = _try_format_inp_path(path_str, workdir)
    if any(c.isspace() or c == "!" for c in candidate) or candidate.startswith(("#", "*")):
        raise InputError(f"ambiguous [files] {key} path: {candidate!r}")
    if len(candidate) > MAX_INP_PATH_LEN:
        raise InputError(
            f"[files] {key} path is {len(candidate)} characters, exceeding Q's "
            f"{MAX_INP_PATH_LEN}-character file-name limit: {candidate!r}; "
            "pass a closer workdir or use a shorter path"
        )
    return candidate


def _parse_inp_exact(text):
    """Parse `text` via rustFEP's parser, preserving exact stepsize/bath_coupling literals."""
    try:
        values = _native.parse_inp(text)
    except ValueError as e:
        raise InputError(str(e)) from None
    raw_dt = _inp.get(text, "MD", "stepsize")
    if raw_dt is not None:
        values["stepsize"] = float(raw_dt.split()[0].replace("D", "E").replace("d", "e"))
    raw_tau = _inp.get(text, "MD", "bath_coupling") or _inp.get(text, "MD", "bath-coupling")
    values["bath_coupling"] = (
        float(raw_tau.split()[0].replace("D", "E").replace("d", "e"))
        if raw_tau is not None
        else 10.0
    )
    return values


def _has_dev_keys_in_text(text):
    if not text:
        return False
    rules = (
        _inp.get(text, "MD", "constraint_rules")
        or _inp.get(text, "MD", "constraint-rules")
        or ""
    ).strip().lower()
    if rules == "dev":
        return True
    return any(
        _inp.get(text, "MD", k) is not None
        for k in (
            "constrain_solvent", "constrain-solvent",
            "constrain_solute", "constrain-solute",
            "constrain_hydrogens", "constrain-hydrogens",
            "constraint_algorithm", "constraint-algorithm",
        )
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
    hmr: bool | None = None
    hmr_target_mass: float | None = None
    solute_constraint_algorithm: str | None = None
    solvent_constraint_algorithm: str | None = None

    # ---- changeable with Engine.update_config()
    steps: int | None = None
    stepsize: float | None = None
    temperature: float | None = None
    thermostat: str | None = None
    bath_coupling: float | None = None
    langevin_friction: float | None = None
    langevin_seed: int | None = None
    constrain_solvent: bool | None = None
    constrain_solute: bool | None = None
    constrain_hydrogens: bool | None = None
    separate_scaling: bool | None = None
    shell_force: float | None = None
    lambdas: tuple | None = None
    foreign_lambdas: tuple = ()
    rest_scale: float = 1.0
    foreign_rest: tuple = ()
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
    _dev_constraints: bool = field(default=True, repr=False, compare=False)
    _memory_restart: bool = field(default=False, repr=False, compare=False)

    def __post_init__(self):
        object.__setattr__(self, "topology", os.fspath(self.topology) if self.topology else "")
        object.__setattr__(self, "fep", os.fspath(self.fep) if self.fep else "")
        object.__setattr__(self, "restart", os.fspath(self.restart) if self.restart else "")
        object.__setattr__(self, "energy_file", os.fspath(self.energy_file) if self.energy_file else "")
        object.__setattr__(
            self, "trajectory_file", os.fspath(self.trajectory_file) if self.trajectory_file else ""
        )
        object.__setattr__(self, "final_file", os.fspath(self.final_file) if self.final_file else "")

        for name, (_, _, kind) in _INP_KEYS.items():
            value = getattr(self, name)
            if value is None:
                continue
            if kind is bool:
                object.__setattr__(self, name, _inp.onoff(value) == "on")
            elif kind is int:
                object.__setattr__(self, name, int(_inp.integer(value)))
            elif kind is float:
                object.__setattr__(self, name, float(_inp.real(value)))
            elif kind is str:
                object.__setattr__(self, name, _fmt(value, str))
        object.__setattr__(self, "rest_scale", float(_inp.real(self.rest_scale)))
        for name in _ALGORITHMS:
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, str(value).strip().lower())
        for name in ("lambdas", "foreign_lambdas", "foreign_rest"):
            values = getattr(self, name)
            if values is not None:
                object.__setattr__(self, name, _inp.real_vector(values, name))
        mask = "\n".join(_inp.mask_rows(self.trajectory_atoms))
        object.__setattr__(self, "trajectory_atoms", mask)
        if self.fep and self.lambdas is not None and not len(self.lambdas):
            raise InputError("an explicit FEP lambda vector must not be empty")
        if any(getattr(self, name) is None for name in _DEFAULTED):
            self._resolve()

        if self.seed and (self.seed < 0 or self.initial_temperature is None):
            raise InputError("a velocity draw requires a positive seed and initial_temperature")
        if not self.trajectory_atoms and self.trajectory > 0:
            object.__setattr__(self, "trajectory_atoms", "all")
        object.__setattr__(self, "lambdas", tuple(self.lambdas))
        for name in RESTRAINT_SECTIONS:
            object.__setattr__(self, name, validate_restraints(name, getattr(self, name)))

        if self.steps < 0:
            raise InputError("steps must be >= 0")
        if self.stepsize <= 0:
            raise InputError("stepsize must be > 0")
        # Validate the fully resolved input through rustFEP's parser.
        inp_text = self._to_inp_text(workdir=self._effective_workdir())
        try:
            _native.parse_inp(inp_text)
        except ValueError as e:
            raise InputError(str(e)) from None

    def _effective_workdir(self) -> Path:
        """Default workdir for rendering `[files]` paths when Engine(cfg) gets no workdir."""
        if self._workdir is not None:
            return Path(self._workdir).expanduser().resolve()
        file_values = (
            self.topology,
            self.fep,
            self.restart,
            self.energy_file,
            self.trajectory_file,
            self.final_file,
        )
        abs_paths = [
            Path(_resolve_path(s, None))
            for s in file_values
            if s and Path(os.fspath(s)).expanduser().is_absolute()
        ]
        if not abs_paths:
            return Path.cwd()
        parents = [p.parent for p in abs_paths]
        try:
            common = Path(os.path.commonpath(parents))
        except ValueError:
            common = parents[0]
        if all(len(_try_format_inp_path(s, common)) <= MAX_INP_PATH_LEN for s in file_values if s):
            return common
        longest_parent = max(abs_paths, key=lambda p: len(os.fspath(p))).parent
        if all(
            len(_try_format_inp_path(s, longest_parent)) <= MAX_INP_PATH_LEN
            for s in file_values
            if s
        ):
            return longest_parent
        return common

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

    def _to_inp_text(self, *, workdir=None, resolving=False):
        """Render this Config to a qdyn `.inp` string."""
        text = self._base_text if self._base_text is not None else ""
        use_dev = bool(self._dev_constraints) or (
            self.solute_constraint_algorithm not in (None, "shake")
            or self.solvent_constraint_algorithm not in (None, "shake")
        )
        if use_dev:
            raw_u = _inp.get(text, "MD", "constraint_rules")
            raw_h = _inp.get(text, "MD", "constraint-rules")
            raw_rules = raw_u if raw_u is not None else raw_h
            if raw_rules is not None:
                text = _inp.set_key(text, "MD", "constraint-rules", None)
                token = (raw_rules.split() or [""])[0].lower()
                if token == "main":
                    text = _inp.set_key(text, "MD", "constraint_rules", "dev")
                else:
                    text = _inp.set_key(text, "MD", "constraint_rules", raw_rules)
            elif resolving and self._base_text is None:
                # Even without a constraint switch the QGPU defaults are LINCS/SETTLE.
                text = _inp.set_key(text, "MD", "constraint_rules", "dev")
        solvent = next(
            (key for key in ("solvent", "water") if _inp.section_lines(text, key) is not None),
            None,
        )
        solvent_nondefault = (
            (self.radial_force is not None and self.radial_force != -1.0)
            or (self.polarisation is not None and not self.polarisation)
            or (self.polarisation_force is not None and self.polarisation_force != -1.0)
            or (self.charge_correction is not None and not self.charge_correction)
        )

        # Normalise [cut_offs] (QGPU hyphen/underscore alias) into [cut-offs].
        if _inp.section_lines(text, "cut_offs") is not None:
            text = _inp.remove_section(text, "cut_offs")

        # Scalar keys (clear any QGPU hyphenated alias before writing canonical underscore key).
        for name, (section, key, kind) in _INP_KEYS.items():
            val = getattr(self, name)
            if section == "solvent":
                section = solvent or "solvent"
            if "_" in key:
                text = _inp.set_key(text, section, key.replace("_", "-"), None)
            if name == "polarisation_force":
                text = _inp.set_key(text, section, "polarisation-force", None)
            if name in ("constrain_solvent", "constrain_solute", "constrain_hydrogens"):
                part = name.split("_", 1)[1]
                if val is None:
                    continue
                text = _inp.set_key(text, "MD", f"shake-{part}", None)
                text = _inp.set_key(text, "MD", f"constrain-{part}", None)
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
            if section == "solvent" and not (solvent or solvent_nondefault):
                continue
            if val is not None:
                text = _inp.set_key(text, section, key, _fmt(val, kind))

        text = _inp.set_key(text, "MD", "rest-scale", None)
        if self.rest_scale != 1.0:
            text = _inp.set_key(text, "MD", "rest_scale", _fmt(self.rest_scale, float))
        else:
            text = _inp.set_key(text, "MD", "rest_scale", None)

        text = _inp.set_key(text, "MD", "constraint-algorithm", None)
        if use_dev and self.solute_constraint_algorithm is not None:
            text = _inp.set_key(
                text, "MD", "constraint_algorithm",
                f"{self.solute_constraint_algorithm} {self.solvent_constraint_algorithm}",
            )

        # [files]
        en_interval = self.energy or 0
        trj_interval = self.trajectory or 0
        in_memory = self._memory_restart and self.initial_temperature is None
        if resolving:
            text = _inp.set_key(
                text, "files", "topology", _PLACEHOLDER_TOPOLOGY if self.topology else None
            )
            text = _inp.set_key(text, "files", "fep", _PLACEHOLDER_FEP if self.fep else None)
            text = _inp.set_key(
                text, "files", "restart", _PLACEHOLDER_RESTART if self.restart or in_memory else None
            )
            text = _inp.set_key(text, "files", "final", _PLACEHOLDER_FINAL)
            text = _inp.set_key(
                text, "files", "energy", _PLACEHOLDER_ENERGY if en_interval > 0 else None
            )
            text = _inp.set_key(
                text, "files", "trajectory", _PLACEHOLDER_TRAJECTORY if trj_interval > 0 else None
            )
        else:
            wd = (
                Path(workdir).expanduser().resolve()
                if workdir is not None
                else self._effective_workdir()
            )
            text = _inp.set_key(
                text,
                "files",
                "topology",
                format_inp_path(self.topology, wd, "topology") if self.topology else None,
            )
            text = _inp.set_key(
                text,
                "files",
                "fep",
                format_inp_path(self.fep, wd, "fep") if self.fep else None,
            )
            text = _inp.set_key(
                text,
                "files",
                "restart",
                format_inp_path(self.restart, wd, "restart") if self.restart
                else (_PLACEHOLDER_RESTART if in_memory else None),
            )
            final_val = (
                format_inp_path(self.final_file, wd, "final")
                if self.final_file
                else _PLACEHOLDER_FINAL
            )
            text = _inp.set_key(text, "files", "final", final_val)

            if en_interval > 0:
                ene_val = (
                    format_inp_path(self.energy_file, wd, "energy")
                    if self.energy_file
                    else _PLACEHOLDER_ENERGY
                )
                text = _inp.set_key(text, "files", "energy", ene_val)
            else:
                text = _inp.set_key(text, "files", "energy", None)

            if trj_interval > 0:
                trj_val = (
                    format_inp_path(self.trajectory_file, wd, "trajectory")
                    if self.trajectory_file
                    else _PLACEHOLDER_TRAJECTORY
                )
                text = _inp.set_key(text, "files", "trajectory", trj_val)
            else:
                text = _inp.set_key(text, "files", "trajectory", None)

        # [trajectory_atoms]
        text = _inp.remove_section(text, "trajectory-atoms")
        if self.trajectory_atoms:
            lines = self.trajectory_atoms.splitlines()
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
        text = _inp.remove_section(text, "foreign-lambdas")
        if self.foreign_lambdas:
            text = _inp.set_section(
                text, "foreign_lambdas", [_inp.real(float(x)) for x in self.foreign_lambdas]
            )
        else:
            text = _inp.remove_section(text, "foreign_lambdas")

        # [foreign_rest]
        text = _inp.remove_section(text, "foreign-rest")
        if self.foreign_rest:
            text = _inp.set_section(
                text, "foreign_rest", [_inp.real(float(x)) for x in self.foreign_rest]
            )
        else:
            text = _inp.remove_section(text, "foreign_rest")

        # Restraint sections.
        for name, (section, _) in RESTRAINT_SECTIONS.items():
            text = _inp.remove_section(text, section.replace("_", "-"))
            items = getattr(self, name)
            if items:
                text = _inp.set_section(text, section, [r._inp_line() for r in items])
            elif not resolving:
                # Preserve text-based distance restraints from _base_text if untouched.
                if name == "dist_restraints" and self._base_text is not None:
                    existing = (
                        _inp.section_lines(self._base_text, section)
                        or _inp.section_lines(self._base_text, section.replace("_", "-"))
                        or []
                    )
                    if any(":" in ln for ln in existing):
                        text = _inp.set_section(text, section, existing)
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
    def _from_text(cls, text, workdir=None, *, resolve_paths=False, write=None,
                   overrides=None, memory_restart=False):
        parse_text = text
        if overrides and "thermostat" in overrides:
            th_ov = overrides["thermostat"]
            parse_text = _inp.set_key(
                parse_text,
                "MD",
                "thermostat",
                None if th_ov is None else _fmt(th_ov, str),
            )
        if overrides and "seed" in overrides:
            seed_ov = overrides["seed"]
            parse_text = _inp.set_key(parse_text, "MD", "random-seed", None)
            parse_text = _inp.set_key(
                parse_text,
                "MD",
                "random_seed",
                None if seed_ov is None else _inp.integer(seed_ov),
            )
        # A QGPU template can omit both restart and initial temperature:
        # run_hrex supplies the draw before the first stage. Resolve that
        # override before applying the CLI's fresh-start requirements.
        if overrides and "initial_temperature" in overrides:
            initial = overrides["initial_temperature"]
            parse_text = _inp.set_key(parse_text, "MD", "initial-temperature", None)
            parse_text = _inp.set_key(
                parse_text, "MD", "initial_temperature",
                None if initial is None else _inp.real(initial),
            )
        if overrides and "restart" in overrides:
            parse_text = _inp.set_key(
                parse_text, "files", "restart",
                _PLACEHOLDER_RESTART if overrides["restart"] else None,
            )
        missing_final = _inp.get(parse_text, "files", "final") is None
        if missing_final:
            parse_text = _inp.set_key(parse_text, "files", "final", _PLACEHOLDER_FINAL)
        raw_energy = _inp.get(parse_text, "intervals", "energy")
        try:
            en_int = int(raw_energy.split()[0]) if raw_energy else 0
        except ValueError:
            en_int = 0
        missing_energy = en_int > 0 and _inp.get(parse_text, "files", "energy") is None
        if missing_energy:
            parse_text = _inp.set_key(parse_text, "files", "energy", _PLACEHOLDER_ENERGY)
        values = _parse_inp_exact(parse_text)
        if missing_final:
            values["final_file"] = ""
        if missing_energy:
            values["energy_file"] = ""
        if memory_restart:
            values["restart"] = ""
        # qdyn ignores the selection entirely when trajectory output is off.
        mask = _inp.section_lines(text, "trajectory_atoms")
        if mask is None:
            mask = _inp.section_lines(text, "trajectory-atoms")
        if mask is not None:
            values["trajectory_atoms"] = "\n".join(_inp.mask_rows(mask))
        if write is not None:
            if not write.get("energy", True) or values["energy_file"] == _PLACEHOLDER_ENERGY:
                values["energy_file"] = ""
            if not write.get("trajectory", True) or values["trajectory_file"] == _PLACEHOLDER_TRAJECTORY:
                values["trajectory_file"] = ""
            if not write.get("final", True):
                values["final_file"] = ""
        if resolve_paths and workdir is not None:
            for k in ("topology", "fep", "restart", "energy_file", "trajectory_file", "final_file"):
                values[k] = _resolve_path(values[k], workdir)
        dist = (
            _inp.section_lines(text, "distance_restraints")
            or _inp.section_lines(text, "distance-restraints")
            or []
        )
        if any(":" in line for line in dist):
            if overrides and "dist_restraints" in overrides:
                text = _inp.remove_section(text, "distance_restraints")
                text = _inp.remove_section(text, "distance-restraints")
            elif values["dist_restraints"]:
                raise InputError(
                    "Config cannot mix named and numbered distance restraints; "
                    "use Engine(path) or replace dist_restraints"
                )
        for name, (_, rcls) in RESTRAINT_SECTIONS.items():
            values[name] = tuple(rcls(*row) for row in values[name])
        values["lambdas"] = tuple(values["lambdas"])
        values["foreign_lambdas"] = tuple(values["foreign_lambdas"])
        values["foreign_rest"] = tuple(values["foreign_rest"])
        if overrides:
            if "energy" in overrides and overrides["energy"] == 0 and "energy_file" not in overrides:
                values["energy_file"] = ""
            if (
                "trajectory" in overrides
                and overrides["trajectory"] == 0
                and "trajectory_file" not in overrides
            ):
                values["trajectory_file"] = ""
            if "foreign_lambdas" in overrides and "foreign_rest" not in overrides:
                values["foreign_rest"] = ()
            if ("polarisation" in overrides and "charge_correction" not in overrides
                    and all(_inp.get(text, section, key) is None
                            for section in ("solvent", "water")
                            for key in ("charge_correction", "charge-correction"))):
                # Re-resolve the implicit default from the new polarization switch.
                values["charge_correction"] = None
            values.update(overrides)
        return cls(
            **values,
            _base_text=text,
            _workdir=str(workdir) if workdir is not None else None,
            _dev_constraints=_has_dev_keys_in_text(text),
            _memory_restart=memory_restart,
        )


_FIELDS = frozenset(f.name for f in fields(Config) if not f.name.startswith("_"))
assert FIXED <= _FIELDS and set(_RESOLVED) <= _FIELDS
