"""QGPU (`qgpu`) CUDA / HIP backend adapter, Q restart I/O, and `ProcessWorkerPool`."""

from __future__ import annotations

import contextlib
import multiprocessing
import os
import shutil
import struct
import tempfile
import uuid
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import fields as dc_fields
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from typing import Self

import numpy as np

from ..config import CONFIG_FIELDS, FIXED, Config
from ..errors import (
    ConstraintError,
    DeviceError,
    InputError,
    QEngineError,
    UnsupportedCapabilityError,
    WorkerDiedError,
)
from ..protocol import (
    AsyncWorker,
    BackendDescriptor,
    Capabilities,
    DeviceKind,
    Precision,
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

# ---- Q Fortran unformatted sequential restart I/O (fallback when native load/write_restart is absent)


def _fortran_read_records(data: bytes) -> list[bytes]:
    records: list[bytes] = []
    pos = 0
    total = len(data)
    while pos < total:
        if pos + 4 > total:
            raise InputError("invalid restart file: truncated record length marker")
        (n,) = struct.unpack_from("<i", data, pos)
        if n < 0:
            raise InputError("invalid restart file: subrecords are not supported")
        end = pos + 4 + n
        if end + 4 > total:
            raise InputError("invalid restart file: truncated record body")
        (tail,) = struct.unpack_from("<i", data, end)
        if tail != n:
            raise InputError("invalid restart file: record length markers disagree")
        records.append(data[pos + 4 : end])
        pos = end + 4
    return records


def _fortran_pack_record(body: bytes) -> bytes:
    marker = struct.pack("<i", len(body))
    return marker + body + marker


def read_q_restart(data: bytes, n_atoms: int, n_shells: int = 0) -> State:
    """Parse a standard Q gfortran unformatted sequential `.re` restart file."""
    recs = _fortran_read_records(data)
    if len(recs) < 2:
        raise InputError("invalid restart file: missing coordinate or velocity record")
    if len(recs[0]) < 4 + 8 * 3 * n_atoms or len(recs[1]) < 4 + 8 * 3 * n_atoms:
        raise InputError("invalid restart file: coordinate or velocity record too short")
    (nat3_x,) = struct.unpack_from("<i", recs[0], 0)
    (nat3_v,) = struct.unpack_from("<i", recs[1], 0)
    expected = 3 * int(n_atoms)
    if nat3_x != expected or nat3_v != expected:
        raise InputError(
            f"restart file atom count mismatch: got {nat3_x // 3} atoms, expected {n_atoms}"
        )
    coords = np.frombuffer(recs[0], dtype="<f8", count=expected, offset=4).astype(
        np.float64
    ).reshape(n_atoms, 3).copy()
    velocities = np.frombuffer(recs[1], dtype="<f8", count=expected, offset=4).astype(
        np.float64
    ).reshape(n_atoms, 3).copy()

    theta_corr = np.zeros(n_shells, dtype=np.float64)
    if len(recs) >= 3 and len(recs[2]) >= 4:
        (file_shells,) = struct.unpack_from("<i", recs[2], 0)
        if file_shells == n_shells and n_shells > 0:
            if len(recs[2]) < 4 + 4 * n_shells:
                raise InputError("invalid restart file: polarisation record too short")
            theta_corr = (
                np.frombuffer(recs[2], dtype="<f4", count=n_shells, offset=4)
                .astype(np.float64)
                .copy()
            )
    return State(
        coords=coords,
        velocities=velocities,
        box=None,
        theta_corr=theta_corr,
    )


def write_q_restart(state: Mapping[str, Any]) -> bytes:
    """Serialize a `State` to standard Q gfortran unformatted sequential `.re` bytes."""
    coords = np.ascontiguousarray(state["coords"], dtype="<f8").ravel()
    velocities = np.ascontiguousarray(state["velocities"], dtype="<f8").ravel()
    chunks = [
        _fortran_pack_record(struct.pack("<i", coords.size) + coords.tobytes()),
        _fortran_pack_record(struct.pack("<i", velocities.size) + velocities.tobytes()),
    ]
    theta = state.get("theta_corr")
    if theta is not None:
        tc = np.ascontiguousarray(theta, dtype="<f4").ravel()
        if tc.size > 0:
            chunks.append(
                _fortran_pack_record(struct.pack("<i", tc.size) + tc.tobytes())
            )
    return b"".join(chunks)


# ---- Exception & restraint translation


def _translate_qgpu_error(exc: Exception, qgpu_mod: Any) -> QEngineError:
    if isinstance(exc, QEngineError):
        return exc
    qg_input = getattr(qgpu_mod, "InputError", ())
    qg_constraint = getattr(qgpu_mod, "ConstraintError", ())
    qg_cuda = getattr(qgpu_mod, "CudaError", ())
    if isinstance(exc, (qg_input, ValueError)):
        return InputError(str(exc))
    if isinstance(exc, qg_constraint):
        return ConstraintError(str(exc))
    if isinstance(exc, qg_cuda):
        return DeviceError(str(exc))
    return QEngineError(str(exc))


def _to_qgpu_restraints(name: str, items: Sequence[Any], qgpu_mod: Any) -> tuple[Any, ...]:
    out: list[Any] = []
    for item in items:
        r = coerce_restraint(name, item)
        if isinstance(r, SeqRestraint):
            out.append(qgpu_mod.SeqRestraint(r.ai, r.aj, r.k, r.ih, r.to_center))
        elif isinstance(r, PosRestraint):
            out.append(
                qgpu_mod.PosRestraint(
                    r.a,
                    r.ipsi,
                    qgpu_mod.Coord(r.x.x, r.x.y, r.x.z),
                    qgpu_mod.Coord(r.k.x, r.k.y, r.k.z),
                )
            )
        elif isinstance(r, DistRestraint):
            out.append(qgpu_mod.DistRestraint(r.ai, r.aj, r.d1, r.d2, r.k, r.ipsi))
        elif isinstance(r, AngRestraint):
            out.append(qgpu_mod.AngRestraint(r.ai, r.aj, r.ak, r.ipsi, r.ang, r.k))
        elif isinstance(r, WallRestraint):
            out.append(
                qgpu_mod.WallRestraint(
                    r.ai, r.aj, r.d, r.k, r.a_morse, r.d_morse, r.ih
                )
            )
    return tuple(out)


def _qgpu_config_field_names(qgpu_mod: Any) -> frozenset[str]:
    cfg_cls = getattr(qgpu_mod, "Config", None)
    if cfg_cls is None:
        return frozenset()
    dc_f = getattr(cfg_cls, "__dataclass_fields__", None)
    if dc_f is not None:
        return frozenset(dc_f.keys())
    try:
        return frozenset(f.name for f in dc_fields(cfg_cls))
    except TypeError:
        return frozenset()


def _normalize_qgpu_run_result(
    native_res: Any,
    *,
    n_steps: int,
    stepsize: float,
    rest_scale: float,
    foreign_rest: Sequence[float],
    energy_file_bytes: bytes | None = None,
) -> RunResult:
    """Normalize `qgpu.RunResult` to the canonical `q_engine.RunResult` contract."""
    steps = np.asarray(native_res.steps, dtype=np.int64)
    raw_fl = getattr(native_res, "foreign_lambdas", None)
    raw_fw = getattr(native_res, "foreign_work", None)
    raw_ffw = getattr(native_res, "final_foreign_work", None)

    fl_arr = (
        None
        if raw_fl is None
        else np.asarray(raw_fl, dtype=np.float64).ravel()
    )
    if fl_arr is None or fl_arr.size == 0:
        foreign_lambdas = None
        foreign_work = None
        final_foreign_work = None
        foreign_rest_arr = None
    else:
        n_targets = fl_arr.size
        foreign_lambdas = fl_arr
        foreign_work = np.asarray(raw_fw, dtype=np.float64).reshape(-1, n_targets)
        final_foreign_work = np.asarray(raw_ffw, dtype=np.float64).ravel()
        fr = np.asarray(foreign_rest, dtype=np.float64).ravel()
        foreign_rest_arr = (
            fr if fr.size == n_targets else np.ones(n_targets, dtype=np.float64)
        )

    return RunResult(
        lambdas=np.asarray(native_res.lambdas, dtype=np.float64),
        steps=steps,
        q_energy=np.asarray(native_res.q_energy, dtype=np.float64),
        upot=np.asarray(native_res.upot, dtype=np.float64),
        ukin=np.asarray(native_res.ukin, dtype=np.float64),
        utot=np.asarray(native_res.utot, dtype=np.float64),
        final_q=np.asarray(native_res.final_q, dtype=np.float64),
        final_upot=float(native_res.final_upot),
        final_ukin=float(native_res.final_ukin),
        final_utot=float(native_res.final_utot),
        n_steps=int(n_steps),
        stepsize=float(stepsize),
        rest_scale=float(rest_scale),
        foreign_lambdas=foreign_lambdas,
        foreign_work=foreign_work,
        final_foreign_work=final_foreign_work,
        foreign_rest=foreign_rest_arr,
        _energy_file_bytes=energy_file_bytes,
    )


class QgpuEngineAdapter:
    """`EngineBackend` adapter wrapping `qgpu.Engine` for CUDA or HIP execution."""

    def __init__(
        self,
        inp: Config | str | os.PathLike[str],
        *,
        capabilities: Capabilities,
        workdir: str | os.PathLike[str] | None = None,
        precision: str = "double",
        device: int = 0,
        log: str | os.PathLike[str] | None = None,
        _qgpu_mod: Any = None,
    ) -> None:
        if precision not in capabilities.precisions:
            raise UnsupportedCapabilityError(
                f"Backend {capabilities.name!r} does not support precision {precision!r}"
            )
        if _qgpu_mod is None:
            import qgpu as _qgpu_mod  # type: ignore[no-redef]
        self._qg = _qgpu_mod
        self._caps = capabilities
        self._precision = precision
        self._device = int(device)
        self._log_path = Path(log).expanduser() if log is not None else None
        self._closed = False
        self._runs = 0
        self._last_log = ""
        self._scratch_dir: Path | None = None
        self._staged_energy_path: Path | None = None
        self._user_energy_file: str = ""
        self._supported_cfg_fields = _qgpu_config_field_names(self._qg)
        self._has_langevin = "langevin_friction" in self._supported_cfg_fields

        cfg = self._coerce_config(inp, workdir)
        self._validate_capabilities_for_config(cfg)
        self._user_energy_file = cfg.energy_file
        self._workdir = (
            Path(workdir).expanduser().resolve()
            if workdir is not None
            else cfg.effective_workdir()
        )

        qg_cfg = self._to_qgpu_config(cfg)
        try:
            self._eng = self._qg.Engine(qg_cfg, device=self._device, precision=precision)
        except Exception as exc:
            self._cleanup_scratch()
            raise _translate_qgpu_error(exc, self._qg) from exc

        self._config = self._snapshot_config()

    def _coerce_config(
        self,
        inp: Config | str | os.PathLike[str],
        workdir: str | os.PathLike[str] | None,
    ) -> Config:
        if isinstance(inp, Config):
            return inp
        if isinstance(inp, os.PathLike) or (isinstance(inp, str) and "\n" not in inp):
            return Config.from_inp(Path(inp))
        return Config.from_inp_text(str(inp), workdir=workdir)

    def _validate_capabilities_for_config(self, cfg: Config) -> None:
        if cfg.is_minimizing:
            raise UnsupportedCapabilityError(
                f"Backend {self._caps.name!r} does not support FIRE energy minimization"
            )
        if cfg.has_neq:
            raise UnsupportedCapabilityError(
                f"Backend {self._caps.name!r} does not support NEQ ([lambda_scaling])"
            )
        if cfg.is_periodic:
            raise UnsupportedCapabilityError(
                f"Backend {self._caps.name!r} does not support periodic boundary conditions"
            )
        if (cfg.thermostat or "").strip().lower() == "langevin" and not self._has_langevin:
            raise UnsupportedCapabilityError(
                f"Backend {self._caps.name!r} does not support thermostat='langevin'"
            )

    def _ensure_scratch_energy_path(self) -> str:
        if self._scratch_dir is None:
            self._scratch_dir = Path(tempfile.mkdtemp(prefix="qeng_qgpu_"))
        if self._staged_energy_path is None:
            self._staged_energy_path = self._scratch_dir / f"energy_{uuid.uuid4().hex[:8]}.en"
        return str(self._staged_energy_path)

    def _cleanup_scratch(self) -> None:
        if self._scratch_dir is not None:
            shutil.rmtree(self._scratch_dir, ignore_errors=True)
            self._scratch_dir = None
        self._staged_energy_path = None

    def _to_qgpu_config(self, cfg: Config) -> Any:
        kwargs: dict[str, Any] = {}
        allowed = self._supported_cfg_fields or CONFIG_FIELDS
        for name in CONFIG_FIELDS:
            if name not in allowed:
                continue
            val = getattr(cfg, name)
            if name in RESTRAINT_SECTIONS:
                val = _to_qgpu_restraints(name, val, self._qg)
            kwargs[name] = val

        # Transparently stage a scratch energy_file when energy > 0 and energy_file == ""
        if (cfg.energy or 0) > 0 and not cfg.energy_file:
            kwargs["energy_file"] = self._ensure_scratch_energy_path()
        else:
            self._staged_energy_path = None

        try:
            return self._qg.Config(**kwargs)
        except Exception as exc:
            raise _translate_qgpu_error(exc, self._qg) from exc

    def _snapshot_config(self) -> Config:
        native_cfg = self._eng.config
        cfg = Config.from_native_config(native_cfg, workdir=self._workdir)
        if self._staged_energy_path is not None:
            cfg = cfg.replace(energy_file=self._user_energy_file)
        return cfg

    def _require_open(self) -> None:
        if self._closed or self._eng is None:
            raise QEngineError("engine is closed")

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            if self._eng is not None and hasattr(self._eng, "close"):
                with contextlib.suppress(QEngineError, OSError, RuntimeError):
                    self._eng.close()
            self._eng = None
        self._cleanup_scratch()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def copy(self) -> QgpuEngineAdapter:
        raise UnsupportedCapabilityError(
            f"Backend {self._caps.name!r} does not support in-process Engine.copy()"
        )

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
        return self._config

    @property
    def n_atoms(self) -> int:
        self._require_open()
        return int(self._eng.n_atoms)

    @property
    def n_states(self) -> int:
        self._require_open()
        if hasattr(self._eng, "n_states"):
            return int(self._eng.n_states)
        native = getattr(self._eng, "_native", None)
        if native is not None and hasattr(native, "n_states"):
            return int(native.n_states)
        return len(self._config.lambdas or ())

    @property
    def runs(self) -> int:
        return self._runs

    @property
    def log(self) -> str:
        return self._last_log

    @property
    def lambdas(self) -> np.ndarray:
        self._require_open()
        return np.asarray(self._config.lambdas or (), dtype=np.float64)

    @property
    def temperature(self) -> float:
        self._require_open()
        return float(self._config.temperature)  # type: ignore[arg-type]

    @property
    def stepsize(self) -> float:
        self._require_open()
        return float(self._config.stepsize)  # type: ignore[arg-type]

    @property
    def rest_scale(self) -> float:
        self._require_open()
        return float(self._config.rest_scale)

    @property
    def foreign_lambdas(self) -> np.ndarray:
        self._require_open()
        return np.asarray(self._config.foreign_lambdas, dtype=np.float64)

    @property
    def foreign_rest(self) -> np.ndarray:
        self._require_open()
        return np.asarray(self._config.foreign_rest, dtype=np.float64)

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
        unknown = set(changes) - CONFIG_FIELDS
        if unknown:
            raise InputError(f"unknown config fields {sorted(unknown)}")
        fixed_hit = set(changes) & FIXED
        if fixed_hit:
            raise UnsupportedCapabilityError(
                f"Backend {self._caps.name!r} cannot change fixed fields {sorted(fixed_hit)} "
                "after Engine construction; create a new Engine instead"
            )
        if (
            "thermostat" in changes
            and changes["thermostat"] is not None
            and str(changes["thermostat"]).strip().lower() == "langevin"
            and not self._has_langevin
        ):
            raise UnsupportedCapabilityError(
                f"Backend {self._caps.name!r} does not support thermostat='langevin'"
            )
        if not self._has_langevin and (
            "langevin_friction" in changes or "langevin_seed" in changes
        ):
            raise UnsupportedCapabilityError(
                f"Backend {self._caps.name!r} does not support langevin_friction/langevin_seed"
            )

        kwargs = dict(changes)
        for rname in RESTRAINT_SECTIONS:
            if rname in kwargs and kwargs[rname] is not None:
                kwargs[rname] = _to_qgpu_restraints(rname, kwargs[rname], self._qg)

        next_energy = kwargs.get("energy", self._config.energy) or 0
        next_user_en_file = (
            os.fspath(kwargs["energy_file"]) if kwargs.get("energy_file") else ""
            if "energy_file" in kwargs
            else self._user_energy_file
        )
        new_staged = self._staged_energy_path
        if next_energy > 0 and not next_user_en_file:
            kwargs["energy_file"] = self._ensure_scratch_energy_path()
            new_staged = self._staged_energy_path
        else:
            if "energy_file" in kwargs:
                kwargs["energy_file"] = next_user_en_file
            elif self._staged_energy_path is not None and next_energy == 0:
                kwargs["energy_file"] = ""
            new_staged = None

        try:
            self._eng.update_config(**kwargs)
        except Exception as exc:
            raise _translate_qgpu_error(exc, self._qg) from exc

        self._user_energy_file = next_user_en_file
        self._staged_energy_path = new_staged
        self._config = self._snapshot_config()

    def run(self, steps: int | None = None) -> RunResult:
        self._require_open()
        if steps is not None:
            self.update_config(steps=int(steps))
        try:
            native_res = self._eng.run()
        except Exception as exc:
            raise _translate_qgpu_error(exc, self._qg) from exc

        en_bytes: bytes | None = None
        if self._staged_energy_path is not None:
            if self._staged_energy_path.exists():
                en_bytes = self._staged_energy_path.read_bytes()
                self._staged_energy_path.unlink(missing_ok=True)
            fhe_path = Path(f"{self._staged_energy_path}.fhe")
            fhe_path.unlink(missing_ok=True)
        elif self._user_energy_file:
            user_en = Path(self._user_energy_file)
            if not user_en.is_absolute():
                user_en = self._workdir / user_en
            if user_en.exists():
                en_bytes = user_en.read_bytes()

        self._runs += 1
        return _normalize_qgpu_run_result(
            native_res,
            n_steps=int(self._config.steps or 0),
            stepsize=float(self._config.stepsize or 0.0),
            rest_scale=float(self._config.rest_scale),
            foreign_rest=self._config.foreign_rest,
            energy_file_bytes=en_bytes,
        )

    def compute(self, istep: int = 0) -> FrameEnergies:
        raise UnsupportedCapabilityError(
            f"Backend {self._caps.name!r} does not support single-point compute()"
        )

    # ---- State & restarts
    def get_state(self) -> State:
        self._require_open()
        try:
            raw = self._eng.get_state()
        except Exception as exc:
            raise _translate_qgpu_error(exc, self._qg) from exc
        coords = np.asarray(raw["coords"], dtype=np.float64).reshape(self.n_atoms, 3).copy()
        velocities = (
            np.asarray(raw["velocities"], dtype=np.float64)
            .reshape(self.n_atoms, 3)
            .copy()
        )
        raw_tc = raw.get("theta_corr")
        theta_corr = (
            np.empty(0, dtype=np.float64)
            if raw_tc is None
            else np.asarray(raw_tc, dtype=np.float64).reshape(-1).copy()
        )
        return State(
            coords=coords,
            velocities=velocities,
            box=None,
            theta_corr=theta_corr,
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
        if "box" in state and state["box"] is not None:
            raise UnsupportedCapabilityError(
                f"Backend {self._caps.name!r} does not support periodic box state"
            )

        # If all 3 native keys are supplied, avoid calling get_state() so recovery after
        # `broken_ = true` works cleanly on qgpu!
        has_all_native = (
            "coords" in state and "velocities" in state and "theta_corr" in state
        )
        cur = None if has_all_native else self.get_state()
        n = self.n_atoms

        def _validate_vec3(val: Any, name: str) -> np.ndarray:
            try:
                arr = np.asarray(val, dtype=np.float64)
            except (TypeError, ValueError, OverflowError) as exc:
                raise InputError(f"invalid {name}") from exc
            if arr.shape != (n, 3):
                if arr.shape == (3 * n,):
                    arr = arr.reshape(n, 3)
                else:
                    raise InputError(
                        f"{name} must have shape ({n}, 3), got {arr.shape}"
                    )
            if not np.isfinite(arr).all():
                raise InputError(f"{name} must be finite")
            return np.ascontiguousarray(arr, dtype=np.float64)

        coords = (
            _validate_vec3(state["coords"], "coords")
            if "coords" in state
            else cur["coords"]  # type: ignore[index]
        )
        velocities = (
            _validate_vec3(state["velocities"], "velocities")
            if "velocities" in state
            else cur["velocities"]  # type: ignore[index]
        )

        expected_shells = (
            None if cur is None else int(cur["theta_corr"].shape[0])
        )
        if "theta_corr" in state:
            tc_val = state["theta_corr"]
            if tc_val is None:
                if expected_shells is not None and expected_shells > 0:
                    raise InputError(
                        f"theta_corr cannot be None when system has {expected_shells} water shells"
                    )
                theta_arr = np.empty(0, dtype=np.float64)
            else:
                try:
                    theta_arr = np.asarray(tc_val, dtype=np.float64)
                except (TypeError, ValueError, OverflowError) as exc:
                    raise InputError("invalid theta_corr") from exc
                if theta_arr.ndim != 1:
                    raise InputError(
                        f"theta_corr must be 1D, got shape {theta_arr.shape}"
                    )
                if expected_shells is not None and theta_arr.shape != (expected_shells,):
                    raise InputError(
                        f"theta_corr must have shape ({expected_shells},), got {theta_arr.shape}"
                    )
                if not np.isfinite(theta_arr).all():
                    raise InputError("theta_corr must be finite")
        else:
            theta_arr = cur["theta_corr"]  # type: ignore[index]

        try:
            self._eng.set_state(
                {
                    "coords": coords,
                    "velocities": velocities,
                    "theta_corr": theta_arr,
                }
            )
        except Exception as exc:
            raise _translate_qgpu_error(exc, self._qg) from exc

    def coordinates(
        self, atoms: Sequence[int] | np.ndarray | None = None
    ) -> np.ndarray:
        self._require_open()
        coords = self.get_state()["coords"]
        if atoms is None:
            return coords.astype(np.float32)
        return coords[np.asarray(atoms, dtype=np.int64)].astype(np.float32)

    def load_restart(self, path: str | os.PathLike[str]) -> None:
        self._require_open()
        target = Path(path).expanduser()
        if not target.is_absolute():
            target = self._workdir / target
        if not target.is_file():
            raise InputError(f"restart file does not exist: {target}")
        if hasattr(self._eng, "load_restart"):
            try:
                self._eng.load_restart(str(target))
                return
            except Exception as exc:
                raise _translate_qgpu_error(exc, self._qg) from exc
        # Fallback for qgpu builds without native load_restart()
        try:
            n_shells = int(self.get_state()["theta_corr"].shape[0])
        except QEngineError:
            n_shells = 0
        parsed = read_q_restart(target.read_bytes(), self.n_atoms, n_shells=n_shells)
        self.set_state(parsed)

    def write_restart(self, path: str | os.PathLike[str]) -> Path:
        self._require_open()
        target = Path(path).expanduser()
        if not target.is_absolute():
            target = self._workdir / target
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(write_q_restart(self.get_state()))
        return target


# ---- Spawned subprocess WorkerPool for CUDA / HIP


def _qgpu_worker_main(
    conn: Any,
    config: Config | str,
    capabilities: Capabilities,
    precision: str,
    device: int,
    workdir: str | None,
    log_path: str | None,
) -> None:
    try:
        # Redirect C++ fd 1 (stdout) cleanly so GPU kernel logs don't pollute parent stdout
        sink = log_path if log_path is not None else os.devnull
        with open(sink, "ab") as log_fh:
            os.dup2(log_fh.fileno(), 1)
        adapter = QgpuEngineAdapter(
            config,
            capabilities=capabilities,
            workdir=workdir,
            precision=precision,
            device=device,
        )
        conn.send(("ok", (adapter.n_atoms, adapter.n_states, adapter.config)))
    except Exception as exc:  # noqa: BLE001
        conn.send(("err", exc))
        return

    try:
        while True:
            msg = conn.recv()
            cmd = msg[0]
            if cmd == "close":
                adapter.close()
                conn.send(("ok", None))
                break
            try:
                if cmd == "update_config":
                    adapter.update_config(**msg[1])
                    conn.send(("ok", adapter.config))
                elif cmd == "run":
                    res = adapter.run(steps=msg[1])
                    conn.send(("ok", res))
                elif cmd == "get_state":
                    conn.send(("ok", adapter.get_state()))
                elif cmd == "set_state":
                    adapter.set_state(msg[1])
                    conn.send(("ok", None))
                elif cmd == "load_restart":
                    adapter.load_restart(msg[1])
                    conn.send(("ok", None))
                elif cmd == "coordinates":
                    conn.send(("ok", adapter.coordinates(msg[1])))
                else:
                    conn.send(("err", InputError(f"unknown worker command {cmd!r}")))
            except Exception as exc:  # noqa: BLE001
                conn.send(("err", exc))
    except EOFError:
        adapter.close()


class ProcessWorker:
    """One addressable simulation worker backed by a spawned subprocess."""

    def __init__(
        self,
        config: Config | str | os.PathLike[str],
        *,
        capabilities: Capabilities,
        precision: str,
        device: int,
        workdir: str | os.PathLike[str] | None,
        log_path: str | None,
        executor: ThreadPoolExecutor,
    ) -> None:
        ctx = multiprocessing.get_context("spawn")
        parent_conn, child_conn = ctx.Pipe()
        self._conn = parent_conn
        self._executor = executor
        self._pending: Future[RunResult] | None = None
        self._closed = False
        cfg_arg = config if isinstance(config, Config) else os.fspath(config)
        wd_arg = os.fspath(workdir) if workdir is not None else None
        self._proc = ctx.Process(
            target=_qgpu_worker_main,
            args=(child_conn, cfg_arg, capabilities, precision, int(device), wd_arg, log_path),
            daemon=True,
        )
        self._proc.start()
        child_conn.close()
        status, payload = self._recv()
        if status == "err":
            self.close()
            raise payload
        self._n_atoms, self._n_states, self._config = payload

    def _recv(self) -> tuple[str, Any]:
        try:
            return self._conn.recv()
        except (EOFError, BrokenPipeError, OSError) as exc:
            raise WorkerDiedError(
                f"QGPU worker process terminated unexpectedly: {exc}"
            ) from exc

    def _call(self, cmd: str, arg: Any = None) -> Any:
        self._wait_pending()
        if self._closed:
            raise QEngineError("worker is closed")
        try:
            self._conn.send((cmd, arg))
        except (EOFError, BrokenPipeError, OSError) as exc:
            raise WorkerDiedError(
                f"QGPU worker IPC pipe closed unexpectedly: {exc}"
            ) from exc
        status, payload = self._recv()
        if status == "err":
            raise payload
        return payload

    def _wait_pending(self) -> None:
        if self._pending is not None:
            fut = self._pending
            self._pending = None
            fut.result()

    @property
    def config(self) -> Config:
        self._wait_pending()
        return self._config

    @property
    def n_atoms(self) -> int:
        return self._n_atoms

    @property
    def n_states(self) -> int:
        return self._n_states

    def update_config(self, **changes: Any) -> None:
        self._config = self._call("update_config", changes)

    def set_state(self, state: Mapping[str, Any]) -> None:
        self._call("set_state", dict(state))

    def get_state(self) -> State:
        return self._call("get_state")

    def load_restart(self, path: str | os.PathLike[str]) -> None:
        self._call("load_restart", os.fspath(path))

    def coordinates(
        self, atoms: Sequence[int] | np.ndarray | None = None
    ) -> np.ndarray:
        return self._call("coordinates", atoms)

    def _run_ipc(self, steps: int | None) -> RunResult:
        try:
            self._conn.send(("run", steps))
        except (EOFError, BrokenPipeError, OSError) as exc:
            raise WorkerDiedError(
                f"QGPU worker IPC pipe closed unexpectedly: {exc}"
            ) from exc
        status, payload = self._recv()
        if status == "err":
            raise payload
        return payload

    def run(self, steps: int | None = None) -> Future[RunResult]:
        self._wait_pending()
        if self._closed:
            raise QEngineError("worker is closed")
        fut = self._executor.submit(self._run_ipc, steps)
        self._pending = fut
        return fut

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._pending is not None:
            fut = self._pending
            self._pending = None
            with contextlib.suppress(QEngineError, OSError, RuntimeError):
                fut.result()
        with contextlib.suppress(EOFError, BrokenPipeError, OSError):
            self._conn.send(("close", None))
            self._conn.recv()
        with contextlib.suppress(OSError):
            self._conn.close()
        self._proc.join(timeout=5.0)
        if self._proc.is_alive():
            self._proc.terminate()
            self._proc.join(timeout=2.0)


class ProcessWorkerPool:
    """Spawned-subprocess `WorkerPool` for CUDA / HIP `qgpu` engines."""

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
    ) -> None:
        if int(n_workers) < 1:
            raise InputError(f"n_workers must be >= 1, got {n_workers}")
        dev_list = tuple(int(d) for d in devices) if devices else (0,)
        conc = int(max_concurrent) if max_concurrent is not None else 10
        if conc < 1:
            raise InputError(f"max_concurrent must be >= 1, got {max_concurrent}")
        self._caps = capabilities
        self._precision = precision
        self._closed = False
        self._executor = ThreadPoolExecutor(max_workers=conc)

        log_base = Path(log_dir).expanduser() if log_dir is not None else None
        if log_base is not None:
            log_base.mkdir(parents=True, exist_ok=True)

        workers: list[ProcessWorker] = []
        try:
            for idx in range(int(n_workers)):
                log_path = str(log_base / f"worker_{idx}.log") if log_base else None
                workers.append(
                    ProcessWorker(
                        config,
                        capabilities=capabilities,
                        precision=precision,
                        device=dev_list[idx % len(dev_list)],
                        workdir=workdir,
                        log_path=log_path,
                        executor=self._executor,
                    )
                )
        except BaseException:
            for w in workers:
                w.close()
            self._executor.shutdown(wait=True)
            raise
        self._workers = tuple(workers)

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


def get_backends() -> list[BackendDescriptor]:
    """Return `BackendDescriptor` for `"cuda"` or `"hip"` without crashing if native `.so` is absent."""
    import qgpu
    from qgpu import _native as qgpu_native

    installed_precisions: set[Precision] = set()
    load_errors: list[str] = []
    detected_kind: DeviceKind = "cuda"

    for prec in ("double", "spfp"):
        if qgpu_native.is_available(prec):
            try:
                mod = qgpu_native.load(prec)
                installed_precisions.add(prec)  # type: ignore[arg-type]
                if str(getattr(mod, "BACKEND", "")).lower() in ("hip", "rocm"):
                    detected_kind = "hip"
            except (ImportError, OSError, RuntimeError) as exc:
                load_errors.append(f"{prec}: {type(exc).__name__}: {exc}")

    if str(getattr(qgpu, "DEVICE_KIND", "")).lower() in ("hip", "rocm"):
        detected_kind = "hip"

    backend_name = detected_kind
    priority = 90 if detected_kind == "hip" else 100
    has_langevin = "langevin_friction" in _qgpu_config_field_names(qgpu)

    if installed_precisions:
        default_prec: Precision = "spfp" if "spfp" in installed_precisions else "double"
        caps = Capabilities(
            name=backend_name,
            engine_family="qgpu",
            device_kind=detected_kind,
            available=True,
            precisions=frozenset(installed_precisions),
            default_precision=default_prec,
            supports_fire=False,
            supports_hmr=True,
            supports_rest2=True,
            supports_foreign_work=True,
            supports_neq=False,
            supports_periodic=False,
            supports_langevin=has_langevin,
            supports_compute=False,
            supports_in_memory_energy=False,
            supports_in_process_copy=False,
        )
    else:
        reason = (
            "; ".join(load_errors)
            if load_errors
            else "qgpu native extension (_core / _core_spfp) is not built or installed"
        )
        caps = Capabilities(
            name=backend_name,
            engine_family="qgpu",
            device_kind=detected_kind,
            available=False,
            unavailable_reason=reason,
            precisions=frozenset({"double"}),
            default_precision="double",
            supports_hmr=True,
            supports_rest2=True,
            supports_foreign_work=True,
            supports_langevin=has_langevin,
        )

    return [
        BackendDescriptor(
            capabilities=caps,
            engine_factory=lambda inp, **kw: QgpuEngineAdapter(
                inp, capabilities=caps, **kw
            ),
            worker_pool_factory=lambda cfg, n, **kw: ProcessWorkerPool(
                cfg, n, capabilities=caps, **kw
            ),
            priority=priority,
        )
    ]


__all__ = [
    "ProcessWorker",
    "ProcessWorkerPool",
    "QgpuEngineAdapter",
    "_normalize_qgpu_run_result",
    "get_backends",
    "read_q_restart",
    "write_q_restart",
]
