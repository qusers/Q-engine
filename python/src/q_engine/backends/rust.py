"""Rust (`rustfep`) CPU and macOS Metal backend adapter & `InProcessWorkerPool`."""

from __future__ import annotations

import contextlib
import os
import shutil
import sys
import tempfile
import uuid
import warnings
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from typing import Self

import numpy as np

from .. import _inp
from ..config import MAX_INP_PATH_LEN, Config, try_format_inp_path
from ..errors import (
    BackendUnavailableError,
    ConstraintError,
    DeviceError,
    InputError,
    QEngineError,
    UnsupportedCapabilityError,
)
from ..protocol import (
    AsyncWorker,
    BackendDescriptor,
    Capabilities,
    State,
    WorkerPool,
)
from ..restraints import (
    RESTRAINT_SECTIONS,
    AngRestraint,
    DistRestraint,
    PosRestraint,
    SeqRestraint,
    WallRestraint,
    coerce_restraint,
)
from ..results import FrameEnergies, RunResult

# Process-wide tracking for `rustfep`'s OnceLock `par::metal()` latch (Section 2.4).
_METAL_LATCHED: bool | None = None


class _Keep:
    pass


_KEEP: Any = _Keep()


def _current_metal_latch(rustfep_mod: Any) -> bool | None:
    native = getattr(rustfep_mod, "_native", None)
    fn = getattr(native, "metal_if_started", None)
    if callable(fn):
        res = fn()
        if res is not None:
            return bool(res)
    return _METAL_LATCHED


def _ensure_metal_mode(rustfep_mod: Any, want_metal: bool, backend_name: str) -> None:
    latched = _current_metal_latch(rustfep_mod)
    if latched is not None and latched != want_metal:
        active = "metal" if latched else "rust-cpu"
        raise BackendUnavailableError(
            f"Cannot switch to backend {backend_name!r}: rustfep has already latched "
            f"process-wide execution to {active!r} (RUSTFEP_METAL={int(latched)}). "
            "Start a new Python process to use the other Rust device mode."
        )
    os.environ["RUSTFEP_METAL"] = "1" if want_metal else "0"


def _mark_metal_latched(want_metal: bool) -> None:
    global _METAL_LATCHED
    if _METAL_LATCHED is None:
        _METAL_LATCHED = want_metal


def _translate_rust_error(exc: Exception, rustfep_mod: Any) -> QEngineError:
    if isinstance(exc, QEngineError):
        return exc
    msg = str(exc)
    if "Metal:" in msg:
        if "no GPU device" in msg:
            return BackendUnavailableError(msg)
        return DeviceError(msg)
    rf_input = getattr(rustfep_mod, "InputError", ())
    rf_constraint = getattr(rustfep_mod, "ConstraintError", ())
    rf_cuda = getattr(rustfep_mod, "CudaError", ())
    if isinstance(exc, (rf_input, ValueError)):
        return InputError(msg)
    if isinstance(exc, rf_constraint):
        return ConstraintError(msg)
    if isinstance(exc, rf_cuda):
        return DeviceError(msg)
    return QEngineError(msg)


def _to_rust_restraints(name: str, items: Sequence[Any], rustfep_mod: Any) -> tuple[Any, ...]:
    out: list[Any] = []
    for item in items:
        r = coerce_restraint(name, item)
        if isinstance(r, SeqRestraint):
            out.append(rustfep_mod.SeqRestraint(r.ai, r.aj, r.k, r.ih, r.to_center))
        elif isinstance(r, PosRestraint):
            out.append(
                rustfep_mod.PosRestraint(
                    r.a,
                    r.ipsi,
                    rustfep_mod.Coord(r.x.x, r.x.y, r.x.z),
                    rustfep_mod.Coord(r.k.x, r.k.y, r.k.z),
                )
            )
        elif isinstance(r, DistRestraint):
            out.append(rustfep_mod.DistRestraint(r.ai, r.aj, r.d1, r.d2, r.k, r.ipsi))
        elif isinstance(r, AngRestraint):
            out.append(rustfep_mod.AngRestraint(r.ai, r.aj, r.ak, r.ipsi, r.ang, r.k))
        elif isinstance(r, WallRestraint):
            out.append(
                rustfep_mod.WallRestraint(
                    r.ai, r.aj, r.d, r.k, r.a_morse, r.d_morse, r.ih
                )
            )
    return tuple(out)


def _wrap_run_result(native_res: Any) -> RunResult:
    return RunResult(
        lambdas=np.asarray(native_res.lambdas, dtype=np.float64),
        steps=np.asarray(native_res.steps, dtype=np.int64),
        q_energy=np.asarray(native_res.q_energy, dtype=np.float64),
        upot=np.asarray(native_res.upot, dtype=np.float64),
        ukin=np.asarray(native_res.ukin, dtype=np.float64),
        utot=np.asarray(native_res.utot, dtype=np.float64),
        final_q=np.asarray(native_res.final_q, dtype=np.float64),
        final_upot=float(native_res.final_upot),
        final_ukin=float(native_res.final_ukin),
        final_utot=float(native_res.final_utot),
        n_steps=int(native_res.n_steps),
        stepsize=float(native_res.stepsize),
        rest_scale=float(getattr(native_res, "rest_scale", 1.0)),
        foreign_lambdas=native_res.foreign_lambdas,
        foreign_work=native_res.foreign_work,
        final_foreign_work=native_res.final_foreign_work,
        foreign_rest=getattr(native_res, "foreign_rest", None),
        time_ps=getattr(native_res, "time_ps", None),
        temperature=getattr(native_res, "temperature", None),
        tfree=getattr(native_res, "tfree", None),
        tfree_solute=getattr(native_res, "tfree_solute", None),
        tfree_solvent=getattr(native_res, "tfree_solvent", None),
        q_terms=getattr(native_res, "q_terms", None),
        system_terms=getattr(native_res, "system_terms", None),
        final_temperature=getattr(native_res, "final_temperature", None),
        final_tfree=getattr(native_res, "final_tfree", None),
        final_tfree_solute=getattr(native_res, "final_tfree_solute", None),
        final_tfree_solvent=getattr(native_res, "final_tfree_solvent", None),
        final_q_terms=getattr(native_res, "final_q_terms", None),
        final_system_terms=getattr(native_res, "final_system_terms", None),
        softcore_method=getattr(native_res, "softcore_method", None),
        softcore_parameters=getattr(native_res, "softcore_parameters", None),
        neq_work=getattr(native_res, "neq_work", None),
        neq_lambda=getattr(native_res, "neq_lambda", None),
        neq_dudl=getattr(native_res, "neq_dudl", None),
        neq_work_frames=getattr(native_res, "neq_work_frames", None),
        log=str(getattr(native_res, "log", "")),
        _backend_result=native_res,
    )


def _wrap_frame_energies(native_fe: Any) -> FrameEnergies:
    return FrameEnergies(
        lambdas=np.asarray(native_fe.lambdas, dtype=np.float64),
        q_energy=np.asarray(native_fe.q_energy, dtype=np.float64),
        upot=float(native_fe.upot),
        q_terms=np.asarray(native_fe.q_terms, dtype=np.float64),
        system_terms=np.asarray(native_fe.system_terms, dtype=np.float64),
        forces=np.asarray(native_fe.forces, dtype=np.float64),
        foreign_lambdas=native_fe.foreign_lambdas,
        foreign_work=native_fe.foreign_work,
        q_term_names=tuple(getattr(native_fe, "q_term_names", ())),
        system_term_names=tuple(getattr(native_fe, "system_term_names", ())),
        rest_scale=float(getattr(native_fe, "rest_scale", 1.0)),
        foreign_rest=getattr(native_fe, "foreign_rest", None),
    )


def _probe_metal_device() -> bool:
    """Return True if macOS reports an accessible default Metal GPU device."""
    if sys.platform != "darwin":
        return False
    import ctypes

    try:
        lib = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
        fn = lib.MTLCreateSystemDefaultDevice
        fn.restype = ctypes.c_void_p
        dev = fn()
        if not dev:
            return False
        # Release retained Objective-C object returned by MTLCreateSystemDefaultDevice
        objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
        sel_fn = objc.sel_registerName
        sel_fn.argtypes = [ctypes.c_char_p]
        sel_fn.restype = ctypes.c_void_p
        msg_send = objc.objc_msgSend
        msg_send.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        msg_send.restype = None
        msg_send(dev, sel_fn(b"release"))
        return True
    except (OSError, AttributeError):
        return False


def _probe_langevin(rustfep_mod: Any) -> bool:
    sample = (
        "[MD]\nsteps 1\nstepsize 1.0\ntemperature 300.0\nthermostat langevin\n"
        "[files]\ntopology a.top\nfinal a.re\n"
    )
    try:
        rustfep_mod._native.parse_inp(sample)
        return True
    except (ValueError, RuntimeError, AttributeError):
        return False


class RustEngineAdapter:
    """`EngineBackend` adapter wrapping `rustfep.Engine` for CPU or Metal execution."""

    def __init__(
        self,
        inp: Config | str | os.PathLike[str],
        *,
        capabilities: Capabilities,
        workdir: str | os.PathLike[str] | None = None,
        precision: str = "double",
        device: int = 0,
        log: str | os.PathLike[str] | None = None,
        _rustfep_mod: Any = None,
    ) -> None:
        if precision != "double":
            raise UnsupportedCapabilityError(
                f"Backend {capabilities.name!r} only supports 'double' precision, got {precision!r}"
            )
        if _rustfep_mod is None:
            import rustfep as _rustfep_mod  # type: ignore[no-redef]
        self._rf = _rustfep_mod
        self._caps = capabilities
        self._precision = "double"
        self._want_metal = capabilities.device_kind == "metal"
        self._closed = False
        self._deferred_final_file: Path | None = None
        self._deferred_energy_file: Path | None = None
        self._deferred_trajectory_file: Path | None = None
        self._staged_trajectory_name: str | None = None
        self._symlink_dir: Path | None = None

        _ensure_metal_mode(self._rf, self._want_metal, capabilities.name)

        # Normalize input and handle >80-char input/output file paths transparently.
        init_inp, eff_workdir, init_deferred = self._prepare_init_input(inp, workdir)
        self._deferred_final_file = init_deferred["final"]
        self._deferred_energy_file = init_deferred["energy"]
        self._deferred_trajectory_file = init_deferred["trajectory"]
        self._staged_trajectory_name = init_deferred["staged_trj"]

        try:
            self._eng = self._rf.Engine(
                init_inp,
                workdir=eff_workdir,
                device=device,
                precision="double",
                log=log,
            )
            _mark_metal_latched(self._want_metal)
        except Exception as exc:
            self._cleanup_symlink_dir()
            raise _translate_rust_error(exc, self._rf) from exc
        finally:
            # rustfep reads topology, FEP, and initial restart eagerly during NativeEngine.__init__
            self._cleanup_symlink_dir()

        # Unified fresh-start Maxwell velocity initialization semantics (Section 3.3).
        cur_cfg = self._eng.config
        min_raw = (_inp.get(self._eng.input_text, "MD", "minimize") or "off").strip().lower()
        is_min = min_raw in ("on", "1", "true", "yes")
        if cur_cfg.initial_temperature is not None and not cur_cfg.restart and not is_min:
            self._draw_initial_velocities(cur_cfg)

    def _cleanup_symlink_dir(self) -> None:
        if self._symlink_dir is not None:
            shutil.rmtree(self._symlink_dir, ignore_errors=True)
            self._symlink_dir = None

    def _short_symlink(self, target: str, link_name: str) -> str:
        if self._symlink_dir is None:
            self._symlink_dir = Path(tempfile.mkdtemp(prefix="qe_"))
        dest = self._symlink_dir / link_name
        if dest.exists() or dest.is_symlink():
            dest.unlink()
        os.symlink(Path(target).expanduser().resolve(), dest)
        return str(dest)

    def _prepare_init_input(
        self,
        inp: Config | str | os.PathLike[str],
        workdir: str | os.PathLike[str] | None,
    ) -> tuple[Any, Path, dict[str, Any]]:
        deferred: dict[str, Any] = {
            "final": None,
            "energy": None,
            "trajectory": None,
            "staged_trj": None,
        }
        if isinstance(inp, Config):
            eff_wd = (
                Path(workdir).expanduser().resolve()
                if workdir is not None
                else inp.effective_workdir()
            )
            cfg = inp
            # Shorten >80-char input files via temporary symlinks
            replacements: dict[str, Any] = {}
            for field_name, short_name in (
                ("topology", "top.top"),
                ("fep", "fep.fep"),
                ("restart", "rst.re"),
            ):
                val = getattr(cfg, field_name)
                if val and len(try_format_inp_path(val, eff_wd)) > MAX_INP_PATH_LEN:
                    replacements[field_name] = self._short_symlink(val, short_name)

            # Defer >80-char output files to Python-side handling
            if (
                cfg.final_file
                and len(try_format_inp_path(cfg.final_file, eff_wd)) > MAX_INP_PATH_LEN
            ):
                deferred["final"] = eff_wd / Path(cfg.final_file).expanduser()
                replacements["final_file"] = ""
            if (
                cfg.energy_file
                and len(try_format_inp_path(cfg.energy_file, eff_wd)) > MAX_INP_PATH_LEN
            ):
                deferred["energy"] = eff_wd / Path(cfg.energy_file).expanduser()
                replacements["energy_file"] = ""
            if (
                cfg.trajectory_file
                and len(try_format_inp_path(cfg.trajectory_file, eff_wd)) > MAX_INP_PATH_LEN
            ):
                deferred["trajectory"] = eff_wd / Path(cfg.trajectory_file).expanduser()
                staged = f".qeng_trj_{uuid.uuid4().hex[:8]}.dcd"
                deferred["staged_trj"] = staged
                replacements["trajectory_file"] = staged

            if replacements:
                cfg = cfg.replace(**replacements)

            # Build a rustfep.Config preserving extra Q sections & write flags cleanly.
            rf_cfg = self._to_rust_config(cfg, eff_wd)
            return rf_cfg, eff_wd, deferred

        if isinstance(inp, os.PathLike) or (isinstance(inp, str) and "\n" not in inp):
            path = Path(inp).expanduser()
            if not path.is_file():
                raise InputError(f"Input file does not exist: {path}")
            eff_wd = (
                Path(workdir).expanduser().resolve()
                if workdir is not None
                else path.resolve().parent
            )
            return path, eff_wd, deferred

        eff_wd = (
            Path(workdir).expanduser().resolve() if workdir is not None else Path.cwd()
        )
        return str(inp), eff_wd, deferred

    def _to_rust_config(self, cfg: Config, eff_wd: Path) -> Any:
        kwargs: dict[str, Any] = {}
        from ..config import CONFIG_FIELDS

        for name in CONFIG_FIELDS:
            val = getattr(cfg, name)
            if name in RESTRAINT_SECTIONS:
                val = _to_rust_restraints(name, val, self._rf)
            kwargs[name] = val
        kwargs["_base_text"] = cfg._base_text
        kwargs["_workdir"] = str(eff_wd)
        kwargs["_dev_constraints"] = cfg._dev_constraints
        kwargs["_memory_restart"] = cfg._memory_restart
        try:
            return self._rf.Config(**kwargs)
        except Exception as exc:
            raise _translate_rust_error(exc, self._rf) from exc

    def _draw_initial_velocities(self, cur_cfg: Any) -> None:
        saved_log_file = getattr(self._eng, "_log_file", None)
        self._eng._log_file = None
        saved_steps = cur_cfg.steps
        saved_energy = cur_cfg.energy
        saved_energy_file = cur_cfg.energy_file
        saved_trajectory = cur_cfg.trajectory
        saved_trajectory_file = cur_cfg.trajectory_file
        saved_final_file = cur_cfg.final_file
        try:
            self._eng.update_config(
                steps=0,
                energy=0,
                energy_file="",
                trajectory=0,
                trajectory_file="",
                final_file="",
            )
            _ensure_metal_mode(self._rf, self._want_metal, self._caps.name)
            self._eng.run()
            _mark_metal_latched(self._want_metal)
            self._eng._runs = 0
            self._eng.last_result = None
            self._eng._last_log = ""
            self._eng.update_config(
                steps=saved_steps,
                energy=saved_energy,
                energy_file=saved_energy_file,
                trajectory=saved_trajectory,
                trajectory_file=saved_trajectory_file,
                final_file=saved_final_file,
            )
        except Exception as exc:
            raise _translate_rust_error(exc, self._rf) from exc
        finally:
            self._eng._log_file = saved_log_file

    def _require_open(self) -> None:
        if self._closed or getattr(self._eng, "_native", None) is None:
            raise QEngineError("engine is closed")

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._eng.close()
        self._cleanup_symlink_dir()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def copy(self) -> RustEngineAdapter:
        self._require_open()
        clone = object.__new__(type(self))
        clone._rf = self._rf
        clone._caps = self._caps
        clone._precision = self._precision
        clone._want_metal = self._want_metal
        clone._closed = False
        clone._eng = self._eng.copy()
        clone._deferred_final_file = self._deferred_final_file
        clone._deferred_energy_file = self._deferred_energy_file
        clone._deferred_trajectory_file = self._deferred_trajectory_file
        clone._staged_trajectory_name = (
            f".qeng_trj_{uuid.uuid4().hex[:8]}.dcd"
            if self._deferred_trajectory_file is not None
            else None
        )
        clone._symlink_dir = None
        return clone

    # ---- Introspection properties
    @property
    def backend(self) -> str:
        return self._caps.name

    @property
    def capabilities(self) -> Capabilities:
        return self._caps

    @property
    def precision(self) -> str:
        return self._precision

    @property
    def config(self) -> Config:
        self._require_open()
        cfg = Config.from_native_config(self._eng.config, workdir=self._eng.workdir)
        overrides: dict[str, Any] = {}
        if self._deferred_final_file is not None:
            overrides["final_file"] = str(self._deferred_final_file)
        if self._deferred_energy_file is not None:
            overrides["energy_file"] = str(self._deferred_energy_file)
        if self._deferred_trajectory_file is not None:
            overrides["trajectory_file"] = str(self._deferred_trajectory_file)
        return cfg.replace(**overrides) if overrides else cfg

    @property
    def n_atoms(self) -> int:
        self._require_open()
        return int(self._eng.n_atoms)

    @property
    def n_states(self) -> int:
        self._require_open()
        return int(self._eng.n_states)

    @property
    def runs(self) -> int:
        return int(self._eng.runs)

    @property
    def log(self) -> str:
        return str(self._eng.log)

    @property
    def lambdas(self) -> np.ndarray:
        self._require_open()
        return np.asarray(self._eng.lambdas, dtype=np.float64)

    @property
    def temperature(self) -> float:
        self._require_open()
        return float(self._eng.temperature)

    @property
    def stepsize(self) -> float:
        self._require_open()
        return float(self._eng.stepsize)

    @property
    def rest_scale(self) -> float:
        self._require_open()
        return float(self._eng.rest_scale)

    @property
    def foreign_lambdas(self) -> np.ndarray:
        self._require_open()
        return np.asarray(self._eng.foreign_lambdas, dtype=np.float64)

    @property
    def foreign_rest(self) -> np.ndarray:
        self._require_open()
        return np.asarray(self._eng.foreign_rest, dtype=np.float64)

    @property
    def positions(self) -> np.ndarray:
        return self.get_state()["coords"]

    @positions.setter
    def positions(self, value: np.ndarray) -> None:
        self.set_state({"coords": value})

    @property
    def velocities(self) -> np.ndarray:
        return self.get_state()["velocities"]

    @velocities.setter
    def velocities(self, value: np.ndarray) -> None:
        self.set_state({"velocities": value})

    @property
    def box(self) -> tuple[np.ndarray, np.ndarray] | None:
        return self.get_state()["box"]

    @box.setter
    def box(self, value: tuple[np.ndarray, np.ndarray] | None) -> None:
        self.set_state({"box": value})

    @property
    def theta_corr(self) -> np.ndarray:
        return self.get_state()["theta_corr"]

    @theta_corr.setter
    def theta_corr(self, value: np.ndarray | None) -> None:
        self.set_state({"theta_corr": value})

    # ---- Dynamics & single-point
    def update_config(self, **changes: Any) -> None:
        self._require_open()
        if not changes:
            return
        if (
            "thermostat" in changes
            and changes["thermostat"] is not None
            and str(changes["thermostat"]).strip().lower() == "langevin"
            and not self._caps.supports_langevin
        ):
            raise UnsupportedCapabilityError(
                f"Backend {self._caps.name!r} does not currently support thermostat='langevin'"
            )

        kwargs = dict(changes)
        for rname in RESTRAINT_SECTIONS:
            if rname in kwargs and kwargs[rname] is not None:
                kwargs[rname] = _to_rust_restraints(rname, kwargs[rname], self._rf)

        deferred_final = self._deferred_final_file
        deferred_energy = self._deferred_energy_file
        deferred_trj = self._deferred_trajectory_file
        staged_trj = self._staged_trajectory_name
        wd = self._eng.workdir

        if "final_file" in kwargs:
            val = os.fspath(kwargs["final_file"]) if kwargs["final_file"] else ""
            if val and len(try_format_inp_path(val, wd)) > MAX_INP_PATH_LEN:
                deferred_final = wd / Path(val).expanduser()
                kwargs["final_file"] = ""
            else:
                deferred_final = None
                kwargs["final_file"] = val

        if "energy_file" in kwargs:
            val = os.fspath(kwargs["energy_file"]) if kwargs["energy_file"] else ""
            if val and len(try_format_inp_path(val, wd)) > MAX_INP_PATH_LEN:
                deferred_energy = wd / Path(val).expanduser()
                kwargs["energy_file"] = ""
            else:
                deferred_energy = None
                kwargs["energy_file"] = val

        if "trajectory_file" in kwargs:
            val = os.fspath(kwargs["trajectory_file"]) if kwargs["trajectory_file"] else ""
            if val and len(try_format_inp_path(val, wd)) > MAX_INP_PATH_LEN:
                deferred_trj = wd / Path(val).expanduser()
                staged_trj = f".qeng_trj_{uuid.uuid4().hex[:8]}.dcd"
                kwargs["trajectory_file"] = staged_trj
            else:
                deferred_trj = None
                staged_trj = None
                kwargs["trajectory_file"] = val

        try:
            self._eng.update_config(**kwargs)
        except TypeError as exc:
            raise InputError(str(exc)) from exc
        except Exception as exc:
            raise _translate_rust_error(exc, self._rf) from exc

        self._deferred_final_file = deferred_final
        self._deferred_energy_file = deferred_energy
        self._deferred_trajectory_file = deferred_trj
        self._staged_trajectory_name = staged_trj

    def run(self, steps: int | None = None) -> RunResult:
        self._require_open()
        _ensure_metal_mode(self._rf, self._want_metal, self._caps.name)

        en_interval_raw = _inp.get(self._eng.input_text, "intervals", "energy")
        try:
            en_interval = int(en_interval_raw.split()[0]) if en_interval_raw else 0
        except ValueError:
            en_interval = 0

        if (
            self._deferred_energy_file is not None
            and en_interval > 0
            and self._eng._native.has_rest
        ):
            warnings.warn(
                "REST2 scales cannot be stored in .en files. No energy file will be written; "
                "use RunResult.append_csv() to save the energy table.",
                RuntimeWarning,
                stacklevel=2,
            )

        staged_trj_path = (
            self._eng.workdir / self._staged_trajectory_name
            if self._staged_trajectory_name is not None
            else None
        )
        try:
            native_res = self._eng.run(steps=steps)
            _mark_metal_latched(self._want_metal)
        except Exception as exc:
            if staged_trj_path is not None and staged_trj_path.exists():
                staged_trj_path.unlink(missing_ok=True)
            raise _translate_rust_error(exc, self._rf) from exc

        if self._deferred_final_file is not None:
            self._deferred_final_file.parent.mkdir(parents=True, exist_ok=True)
            self._deferred_final_file.write_bytes(self._eng.restart_bytes())

        if (
            self._deferred_energy_file is not None
            and not native_res.has_rest
            and native_res.foreign_lambdas is None
            and native_res.energy_file_bytes()
        ):
            self._deferred_energy_file.parent.mkdir(parents=True, exist_ok=True)
            native_res.write_energy_file(self._deferred_energy_file)

        if (
            self._deferred_trajectory_file is not None
            and staged_trj_path is not None
            and staged_trj_path.exists()
        ):
            self._deferred_trajectory_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(staged_trj_path), str(self._deferred_trajectory_file))

        return _wrap_run_result(native_res)

    def compute(self, istep: int = 0) -> FrameEnergies:
        self._require_open()
        _ensure_metal_mode(self._rf, self._want_metal, self._caps.name)
        try:
            native_fe = self._eng.compute(istep=istep)
            _mark_metal_latched(self._want_metal)
        except Exception as exc:
            raise _translate_rust_error(exc, self._rf) from exc
        return _wrap_frame_energies(native_fe)

    # ---- State & restarts
    def get_state(self) -> State:
        self._require_open()
        try:
            raw = self._eng.get_state()
        except Exception as exc:
            raise _translate_rust_error(exc, self._rf) from exc
        theta = raw.get("theta_corr")
        if theta is None:
            theta_arr = np.empty(0, dtype=np.float64)
        else:
            theta_arr = np.asarray(theta, dtype=np.float64).reshape(-1).copy()
        box = raw.get("box")
        box_copy = (
            None
            if box is None
            else (
                np.asarray(box[0], dtype=np.float64).copy(),
                np.asarray(box[1], dtype=np.float64).copy(),
            )
        )
        return State(
            coords=np.asarray(raw["coords"], dtype=np.float64).copy(),
            velocities=np.asarray(raw["velocities"], dtype=np.float64).copy(),
            box=box_copy,
            theta_corr=theta_arr,
        )

    def set_state(self, state: Mapping[str, Any]) -> None:
        self._require_open()
        if not isinstance(state, Mapping):
            raise InputError(f"state must be a mapping, got {type(state).__name__}")
        if not state:
            raise InputError("state mapping must not be empty")
        unknown = set(state) - {"coords", "velocities", "box", "theta_corr"}
        if unknown:
            raise InputError(f"unknown state keys {sorted(unknown)}")
        payload = dict(state)
        if "theta_corr" in payload:
            n_shells = int(getattr(self._eng._native, "n_shells", 0))
            tc = payload["theta_corr"]
            if tc is None:
                if n_shells > 0:
                    raise InputError(
                        f"theta_corr cannot be None when system has {n_shells} water shells"
                    )
                payload["theta_corr"] = None
            else:
                arr = np.asarray(tc, dtype=np.float64)
                if arr.ndim != 1:
                    raise InputError(
                        f"theta_corr must be 1D with shape ({n_shells},), got {arr.shape}"
                    )
                if arr.shape != (n_shells,):
                    raise InputError(
                        f"theta_corr must have shape ({n_shells},), got {arr.shape}"
                    )
                if not np.isfinite(arr).all():
                    raise InputError("theta_corr must be finite")
                payload["theta_corr"] = None if n_shells == 0 else arr
        try:
            self._eng.set_state(payload)
        except Exception as exc:
            raise _translate_rust_error(exc, self._rf) from exc

    def coordinates(
        self, atoms: Sequence[int] | np.ndarray | None = None
    ) -> np.ndarray:
        self._require_open()
        try:
            return np.asarray(self._eng.coordinates(atoms=atoms), dtype=np.float32)
        except Exception as exc:
            raise _translate_rust_error(exc, self._rf) from exc

    def load_restart(self, path: str | os.PathLike[str]) -> None:
        self._require_open()
        try:
            self._eng.load_restart(path)
        except Exception as exc:
            raise _translate_rust_error(exc, self._rf) from exc

    def write_restart(self, path: str | os.PathLike[str]) -> Path:
        self._require_open()
        target = self._eng.workdir / Path(path).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            return Path(self._eng.write_restart(target))
        except Exception as exc:
            raise _translate_rust_error(exc, self._rf) from exc


class InProcessWorker:
    """One addressable simulation worker backed by an in-process `RustEngineAdapter`."""

    def __init__(
        self,
        engine: RustEngineAdapter,
        executor: ThreadPoolExecutor,
    ) -> None:
        self._engine = engine
        self._executor = executor
        self._pending: Future[RunResult] | None = None

    def _wait_pending(self) -> None:
        if self._pending is not None:
            fut = self._pending
            self._pending = None
            fut.result()

    @property
    def config(self) -> Config:
        self._wait_pending()
        return self._engine.config

    @property
    def n_atoms(self) -> int:
        self._wait_pending()
        return self._engine.n_atoms

    @property
    def n_states(self) -> int:
        self._wait_pending()
        return self._engine.n_states

    def update_config(self, **changes: Any) -> None:
        self._wait_pending()
        self._engine.update_config(**changes)

    def set_state(self, state: Mapping[str, Any]) -> None:
        self._wait_pending()
        self._engine.set_state(state)

    def get_state(self) -> State:
        self._wait_pending()
        return self._engine.get_state()

    def load_restart(self, path: str | os.PathLike[str]) -> None:
        self._wait_pending()
        self._engine.load_restart(path)

    def coordinates(
        self, atoms: Sequence[int] | np.ndarray | None = None
    ) -> np.ndarray:
        self._wait_pending()
        return self._engine.coordinates(atoms=atoms)

    def run(self, steps: int | None = None) -> Future[RunResult]:
        self._wait_pending()
        fut = self._executor.submit(self._engine.run, steps)
        self._pending = fut
        return fut

    def close(self) -> None:
        if self._pending is not None:
            fut = self._pending
            self._pending = None
            with contextlib.suppress(QEngineError, OSError, RuntimeError):
                fut.result()
        self._engine.close()


class InProcessWorkerPool:
    """In-process `WorkerPool` cloning one loaded Rust engine across N workers."""

    def __init__(
        self,
        config: Config | str | os.PathLike[str],
        n_workers: int,
        *,
        capabilities: Capabilities,
        precision: str = "double",
        devices: Sequence[int] | None = None,
        max_concurrent: int | None = None,
        workdir: str | os.PathLike[str] | None = None,
        log_dir: str | os.PathLike[str] | None = None,
        _rustfep_mod: Any = None,
    ) -> None:
        if int(n_workers) < 1:
            raise InputError(f"n_workers must be >= 1, got {n_workers}")
        if _rustfep_mod is None:
            import rustfep as _rustfep_mod  # type: ignore[no-redef]
        _ = devices
        self._caps = capabilities
        self._precision = precision
        self._closed = False

        if max_concurrent is None:
            if capabilities.device_kind == "metal" or int(_rustfep_mod.threads()) > 1:
                workers_cap = 1
            else:
                workers_cap = min(int(n_workers), os.cpu_count() or 1)
        else:
            if int(max_concurrent) < 1:
                raise InputError(f"max_concurrent must be >= 1, got {max_concurrent}")
            workers_cap = int(max_concurrent)

        self._executor = ThreadPoolExecutor(max_workers=workers_cap)
        log_base = Path(log_dir).expanduser() if log_dir is not None else None
        if log_base is not None:
            log_base.mkdir(parents=True, exist_ok=True)

        proto = RustEngineAdapter(
            config,
            capabilities=capabilities,
            workdir=workdir,
            precision=precision,
            _rustfep_mod=_rustfep_mod,
        )
        try:
            engines: list[RustEngineAdapter] = []
            for idx in range(int(n_workers)):
                eng = proto.copy()
                if log_base is not None:
                    log_path = log_base / f"worker_{idx}.log"
                    log_path.write_text("")
                    eng._eng._log_file = log_path
                engines.append(eng)
        finally:
            proto.close()

        self._workers: tuple[InProcessWorker, ...] = tuple(
            InProcessWorker(eng, self._executor) for eng in engines
        )

    @property
    def backend(self) -> str:
        return self._caps.name

    @property
    def precision(self) -> str:
        return self._precision

    @property
    def workers(self) -> Sequence[AsyncWorker]:
        return self._workers

    def __len__(self) -> int:
        return len(self._workers)

    def __getitem__(self, index: int) -> AsyncWorker:
        return self._workers[index]

    def __iter__(self) -> Iterator[AsyncWorker]:
        return iter(self._workers)

    def __enter__(self) -> WorkerPool:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def submit_all(self, steps: int | None = None) -> list[Future[RunResult]]:
        return [w.run(steps=steps) for w in self._workers]

    def run_all(self, steps: int | None = None) -> list[RunResult]:
        futs = self.submit_all(steps=steps)
        return [f.result() for f in futs]

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for w in self._workers:
            w.close()
        self._executor.shutdown(wait=True)


def _make_parse_inp(rustfep_mod: Any):
    def _parse(text: str) -> dict[str, Any]:
        try:
            return dict(rustfep_mod.config._parse_inp_exact(text))
        except Exception as exc:
            raise _translate_rust_error(exc, rustfep_mod) from exc

    return _parse


def get_backends() -> list[BackendDescriptor]:
    """Return `BackendDescriptor` entries for `rust-cpu` and (on macOS) `metal`."""
    import rustfep

    supports_langevin = _probe_langevin(rustfep)
    parse_inp_fn = _make_parse_inp(rustfep)

    cpu_caps = Capabilities(
        name="rust-cpu",
        engine_family="rust",
        device_kind="cpu",
        available=True,
        precisions=frozenset({"double"}),
        default_precision="double",
        supports_fire=True,
        supports_hmr=True,
        supports_rest2=True,
        supports_foreign_work=True,
        supports_neq=True,
        supports_periodic=True,
        supports_langevin=supports_langevin,
        supports_compute=True,
        supports_in_memory_energy=True,
        supports_in_process_copy=True,
    )

    descriptors: list[BackendDescriptor] = [
        BackendDescriptor(
            capabilities=cpu_caps,
            engine_factory=lambda inp, **kw: RustEngineAdapter(
                inp, capabilities=cpu_caps, **kw
            ),
            worker_pool_factory=lambda cfg, n, **kw: InProcessWorkerPool(
                cfg, n, capabilities=cpu_caps, **kw
            ),
            priority=50,
            parse_inp=parse_inp_fn,
        )
    ]

    if sys.platform == "darwin":
        compiled_metal = bool(getattr(rustfep, "METAL_AVAILABLE", False))
        if not compiled_metal:
            metal_ok = False
            metal_reason: str | None = "built without cargo feature 'metal'"
        elif not _probe_metal_device():
            metal_ok = False
            metal_reason = "no Metal GPU device available"
        else:
            metal_ok = True
            metal_reason = None
        metal_caps = Capabilities(
            name="metal",
            engine_family="rust",
            device_kind="metal",
            available=metal_ok,
            unavailable_reason=metal_reason,
            precisions=frozenset({"double"}),
            default_precision="double",
            supports_fire=True,
            supports_hmr=True,
            supports_rest2=True,
            supports_foreign_work=True,
            supports_neq=True,
            supports_periodic=False,
            supports_langevin=supports_langevin,
            supports_compute=True,
            supports_in_memory_energy=True,
            supports_in_process_copy=True,
        )
        descriptors.append(
            BackendDescriptor(
                capabilities=metal_caps,
                engine_factory=lambda inp, **kw: RustEngineAdapter(
                    inp, capabilities=metal_caps, **kw
                ),
                worker_pool_factory=lambda cfg, n, **kw: InProcessWorkerPool(
                    cfg, n, capabilities=metal_caps, **kw
                ),
                priority=80,
                parse_inp=parse_inp_fn,
            )
        )

    return descriptors


__all__ = [
    "InProcessWorker",
    "InProcessWorkerPool",
    "RustEngineAdapter",
    "get_backends",
]
