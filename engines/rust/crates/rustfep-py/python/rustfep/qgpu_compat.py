"""Drop-in compatibility shim so QGPU's unmodified `fep` package runs on rustFEP.

One-line workflow switch (G7 criterion I3 of docs/qgpu-features.md)::

    import rustfep.qgpu_compat; rustfep.qgpu_compat.install()
    import fep.run_hrex
    fep.run_hrex.main([...])

What `install()` adapts (without editing any `fep` source):

- Aliases ``sys.modules["qgpu"]`` (and ``qgpu.{config,engine,energy,errors,restraints,hrex}``)
  to this module, exporting ``Config``, ``Engine``, ``RunResult``, ``QgpuError``,
  ``InputError``, ``ConstraintError``, ``CudaError``, and the restraint dataclasses.
- Accepts and ignores QGPU/GPU-specific arguments: ``device`` (no CUDA device selection)
  and ``precision="spfp"`` (rustFEP always computes in f64 double precision).
- Replaces ``fep.async_engine.AsyncEngine`` with ``InProcessAsyncEngine`` so multi-window
  replica exchange runs in-process on rustFEP's shared Rayon thread pool (avoiding
  multiprocessing ``spawn`` and thread oversubscription), cloning one loaded engine per
  window in memory.
- Provides QGPU's ``Engine.__init__`` fresh-start velocity initialisation, non-None
  ``theta_corr`` array in ``get_state()`` (so ``save_states``/``load_states`` works on
  0-shell systems too), and deferred Python-side writes when an output path exceeds Q's
  80-character ``prmfile`` limit.
"""

from concurrent.futures import Future
import importlib.abc
from pathlib import Path
import sys
import types
import warnings

import numpy as np

from . import _inp, config as _config_mod, energy as _energy_mod, engine as _engine_mod
from . import errors as _errors_mod, hrex, restraints as _restraints_mod
from .config import FIXED, MAX_INP_PATH_LEN, Config, _try_format_inp_path
from .energy import RunResult
from .engine import _KEEP, Engine as _BaseEngine, _interval
from .errors import ConstraintError, CudaError, InputError, QgpuError
from .restraints import (
    AngRestraint,
    Coord,
    DistRestraint,
    PosRestraint,
    SeqRestraint,
    WallRestraint,
)

__all__ = [
    "Engine",
    "Config",
    "FIXED",
    "RunResult",
    "QgpuError",
    "InputError",
    "ConstraintError",
    "CudaError",
    "Coord",
    "SeqRestraint",
    "DistRestraint",
    "AngRestraint",
    "WallRestraint",
    "PosRestraint",
    "hrex",
    "InProcessAsyncEngine",
    "EngineDied",
    "Workers",
    "install",
    "uninstall",
    "clear_engine_cache",
]


class Engine(_BaseEngine):
    """`rustfep.Engine` with QGPU workflow compatibility.

    - Accepts `device` (ignored; CPU/Metal) and `precision="spfp"` (accepted and
      ignored; rustFEP always computes in f64 double precision).
    - On a fresh start (`Config` with `initial_temperature` and no `restart`),
      initialises Maxwell velocities at construction time as QGPU's `Handler::start_fresh`
      does so `get_state()` immediately holds the starting velocities.
    - Returns an empty float64 array (never `None`) for `get_state()["theta_corr"]`
      when there are no water shells, matching QGPU's `bindings.cpp`.
    - Handles output paths (`final_file`, `energy_file`) longer than Q's 80-character
      `.inp` field limit by writing them directly from Python after `run()`.
    """

    def __init__(self, inp, workdir=None, *, device=0, precision="double", log=None):
        if precision not in ("double", "spfp"):
            raise InputError(
                f"unsupported precision {precision!r}: expected 'double' or 'spfp'"
            )
        self._requested_precision = precision
        self._deferred_final_file: Path | None = None
        self._deferred_energy_file: Path | None = None
        super().__init__(inp, workdir, device=device, precision="double", log=log)

        if (
            isinstance(inp, Config)
            and inp.initial_temperature is not None
            and not inp.restart
            and (_inp.get(self._text, "MD", "minimize") or "off").strip().lower()
            not in ("on", "1", "true", "yes")
        ):
            saved_log_file, self._log_file = self._log_file, None
            saved_steps = inp.steps
            saved_energy = inp.energy
            saved_energy_file = inp.energy_file
            saved_trajectory = inp.trajectory
            saved_trajectory_file = inp.trajectory_file
            saved_final_file = inp.final_file
            try:
                super().update_config(
                    steps=0,
                    energy=0,
                    energy_file="",
                    trajectory=0,
                    trajectory_file="",
                    final_file="",
                )
                super().run()
                self._runs = 0
                self.last_result = None
                self._last_log = ""
                self.update_config(
                    steps=saved_steps,
                    energy=saved_energy,
                    energy_file=saved_energy_file,
                    trajectory=saved_trajectory,
                    trajectory_file=saved_trajectory_file,
                    final_file=saved_final_file,
                )
            finally:
                self._log_file = saved_log_file

    def copy(self):
        eng = super().copy()
        eng._requested_precision = self._requested_precision
        eng._deferred_final_file = self._deferred_final_file
        eng._deferred_energy_file = self._deferred_energy_file
        return eng

    def update_config(
        self,
        *,
        energy_file=_KEEP,
        final_file=_KEEP,
        **kwargs,
    ):
        deferred_final = self._deferred_final_file
        deferred_energy = self._deferred_energy_file
        if final_file is not _KEEP:
            if final_file and len(_try_format_inp_path(final_file, self._workdir)) > MAX_INP_PATH_LEN:
                deferred_final = self._workdir / Path(final_file).expanduser()
                final_file = ""
            else:
                deferred_final = None
        if energy_file is not _KEEP:
            if energy_file and len(_try_format_inp_path(energy_file, self._workdir)) > MAX_INP_PATH_LEN:
                deferred_energy = self._workdir / Path(energy_file).expanduser()
                energy_file = ""
            else:
                deferred_energy = None
        super().update_config(energy_file=energy_file, final_file=final_file, **kwargs)
        self._deferred_final_file = deferred_final
        self._deferred_energy_file = deferred_energy

    def set_input(self, inp):
        super().set_input(inp)
        self._deferred_energy_file = None
        self._deferred_final_file = None

    def run(self, steps=None) -> RunResult:
        self._require_open()
        if (
            self._deferred_energy_file is not None
            and _interval(self._text, "energy") > 0
            and self._native.has_rest
        ):
            warnings.warn(
                "REST2 scales cannot be stored in .en files. No energy file will be written; "
                "use RunResult.append_csv() to save the energy table.",
                RuntimeWarning, stacklevel=2,
            )
        res = super().run(steps=steps)
        if self._deferred_final_file is not None:
            self._deferred_final_file.parent.mkdir(parents=True, exist_ok=True)
            self._deferred_final_file.write_bytes(self.restart_bytes())
        # A long path must not bypass qdyn::writes_table_only.
        if (self._deferred_energy_file is not None and not res.has_rest
                and res.foreign_lambdas is None and res.energy_file_bytes()):
            self._deferred_energy_file.parent.mkdir(parents=True, exist_ok=True)
            res.write_energy_file(self._deferred_energy_file)
        return res

    def get_state(self):
        s = super().get_state()
        if s["theta_corr"] is None:
            s["theta_corr"] = np.empty(0, dtype=np.float64)
        return s


class EngineDied(RuntimeError):
    """Compatibility exception matching `fep.async_engine.EngineDied`."""


# Prototype cache so creating N `InProcessAsyncEngine` windows for the same Config
# parses the topology and FEP file once and clones in memory via `Engine.copy()`.
_PROTO_CACHE: dict[str, object] = {"config": None, "engine": None, "live": 0}


def clear_engine_cache() -> None:
    """Release any cached prototype engine held by `InProcessAsyncEngine`."""
    proto = _PROTO_CACHE["engine"]
    if proto is not None:
        proto.close()
    _PROTO_CACHE["config"] = None
    _PROTO_CACHE["engine"] = None
    _PROTO_CACHE["live"] = 0


class InProcessAsyncEngine:
    """Drop-in in-process replacement for QGPU's `fep.async_engine.AsyncEngine`.

    Runs on rustFEP's shared Rayon thread pool in the calling process (no
    multiprocessing `spawn`, no thread oversubscription). `device` and `precision`
    are accepted and ignored; `run()` returns an already-completed
    `concurrent.futures.Future` carrying the `RunResult`.
    """

    def __init__(self, config, device=0, precision="spfp", log=None):
        if isinstance(config, Config) and log is None:
            # Config equality intentionally ignores template text and working
            # directory. Only the same frozen Config identifies one prototype.
            if _PROTO_CACHE["config"] is config and _PROTO_CACHE["engine"] is not None:
                self._engine = _PROTO_CACHE["engine"].copy()
            else:
                clear_engine_cache()
                proto = Engine(config, device=device, precision=precision)
                _PROTO_CACHE["config"] = config
                _PROTO_CACHE["engine"] = proto
                self._engine = proto.copy()
            self._prototype = _PROTO_CACHE["engine"]
            _PROTO_CACHE["live"] += 1
        else:
            self._engine = Engine(config, device=device, precision=precision, log=log)
            self._prototype = None
        self._closed = False

    def run(self) -> Future:
        fut: Future = Future()
        try:
            fut.set_result(self._engine.run())
        except BaseException as exc:
            fut.set_exception(exc)
        return fut

    def update_config(self, **changes):
        return self._engine.update_config(**changes)

    def set_state(self, state):
        return self._engine.set_state(state)

    def get_state(self):
        return self._engine.get_state()

    def load_restart(self, path):
        return self._engine.load_restart(str(path))

    def coordinates(self, atoms):
        return self._engine.coordinates(atoms)

    @property
    def config(self) -> Config:
        return self._engine.config

    @property
    def n_atoms(self) -> int:
        return self._engine.n_atoms

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._engine.close()
        if self._prototype is not None and self._prototype is _PROTO_CACHE["engine"]:
            _PROTO_CACHE["live"] = max(0, _PROTO_CACHE["live"] - 1)
            if _PROTO_CACHE["live"] == 0:
                clear_engine_cache()

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self.close()


class Workers:
    """In-process compatibility stand-in for `qgpu.hrex.Workers`.

    Accepts `n`, `device`, and `precision` and ignores them (runs in-process on
    rustFEP's shared Rayon thread pool).
    """

    def __init__(self, config, n=1, device=0, precision="spfp"):
        if int(n) < 1:
            raise InputError("need at least one worker")
        self._n = int(n)
        self.config = config
        self._engine = Engine(config, device=device, precision=precision)

    def __len__(self):
        return self._n

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self.close()

    def prepare(self, windows, steps=5000, scales=None):
        return hrex.prepare(self._engine, windows, steps=steps, scales=scales)

    def finish(self):
        pass

    def close(self):
        self._engine.close()


_STATE: dict[str, object] = {
    "installed": False,
    "saved_modules": {},
    "finder": None,
    "orig_async_engine": None,
    "patched_async_module": None,
    "patched_run_hrex": None,
}


class _AsyncEngineLoader(importlib.abc.Loader):
    def __init__(self, wrapped):
        self._wrapped = wrapped

    def create_module(self, spec):
        if hasattr(self._wrapped, "create_module"):
            return self._wrapped.create_module(spec)
        return None

    def exec_module(self, module):
        self._wrapped.exec_module(module)
        _STATE["orig_async_engine"] = getattr(module, "AsyncEngine", None)
        _STATE["patched_async_module"] = module
        module.AsyncEngine = InProcessAsyncEngine


class _AsyncEngineFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname != "fep.async_engine":
            return None
        for finder in list(sys.meta_path):
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is not None and spec.loader is not None:
                spec.loader = _AsyncEngineLoader(spec.loader)
                return spec
        return None


def _make_engine_submodule() -> types.ModuleType:
    mod = types.ModuleType("qgpu.engine")
    mod.Engine = Engine
    return mod


def install(*, patch_async_engine: bool = True):
    """Register `rustfep.qgpu_compat` as `qgpu` in `sys.modules`.

    When `patch_async_engine` is True (the default), also adapts
    `fep.async_engine.AsyncEngine` to run in-process on rustFEP without
    modifying any `fep` source file. Returns this module.
    """
    this_mod = sys.modules[__name__]
    submodules = {
        "qgpu": this_mod,
        "qgpu.config": _config_mod,
        "qgpu.engine": _make_engine_submodule(),
        "qgpu.energy": _energy_mod,
        "qgpu.errors": _errors_mod,
        "qgpu.restraints": _restraints_mod,
        "qgpu.hrex": hrex,
    }
    if not _STATE["installed"]:
        saved = {}
        for name in submodules:
            if name in sys.modules:
                saved[name] = sys.modules[name]
        _STATE["saved_modules"] = saved
    for name, mod in submodules.items():
        sys.modules[name] = mod

    if patch_async_engine:
        if "fep.async_engine" in sys.modules:
            ae_mod = sys.modules["fep.async_engine"]
            if _STATE["orig_async_engine"] is None:
                _STATE["orig_async_engine"] = getattr(ae_mod, "AsyncEngine", None)
            _STATE["patched_async_module"] = ae_mod
            ae_mod.AsyncEngine = InProcessAsyncEngine
            if "fep.run_hrex" in sys.modules:
                rh_mod = sys.modules["fep.run_hrex"]
                _STATE["patched_run_hrex"] = rh_mod
                rh_mod.AsyncEngine = InProcessAsyncEngine
        elif _STATE["finder"] is None:
            finder = _AsyncEngineFinder()
            _STATE["finder"] = finder
            sys.meta_path.insert(0, finder)

    _STATE["installed"] = True
    return this_mod


def uninstall() -> None:
    """Undo `install()`, restoring `sys.modules`, `sys.meta_path` and `fep.async_engine`."""
    clear_engine_cache()
    finder = _STATE["finder"]
    if finder is not None and finder in sys.meta_path:
        sys.meta_path.remove(finder)
    _STATE["finder"] = None

    ae_mod = _STATE["patched_async_module"]
    orig_ae = _STATE["orig_async_engine"]
    if ae_mod is not None and orig_ae is not None:
        ae_mod.AsyncEngine = orig_ae
    rh_mod = _STATE["patched_run_hrex"]
    if rh_mod is not None and orig_ae is not None:
        rh_mod.AsyncEngine = orig_ae
    _STATE["patched_async_module"] = None
    _STATE["patched_run_hrex"] = None
    _STATE["orig_async_engine"] = None

    saved = _STATE["saved_modules"]
    for name in (
        "qgpu",
        "qgpu.config",
        "qgpu.engine",
        "qgpu.energy",
        "qgpu.errors",
        "qgpu.restraints",
        "qgpu.hrex",
    ):
        if name in saved:
            sys.modules[name] = saved[name]
        else:
            sys.modules.pop(name, None)
    _STATE["saved_modules"] = {}
    _STATE["installed"] = False
