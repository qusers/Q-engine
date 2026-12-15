"""User-facing unified `Engine` facade and `create_worker_pool` factory."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from typing import Self

import numpy as np

from . import _inp
from .config import Config
from .errors import InputError
from .protocol import Capabilities, EngineBackend, State, WorkerPool
from .registry import resolve_backend_and_precision
from .results import FrameEnergies, RunResult


def _infer_requirements_from_inp(inp: Config | str | os.PathLike[str]) -> dict[str, bool]:
    if isinstance(inp, Config):
        return inp.infer_requirements()
    text: str | None = None
    if isinstance(inp, os.PathLike) or (isinstance(inp, str) and "\n" not in inp):
        p = Path(inp).expanduser()
        if p.is_file():
            text = p.read_text()
    elif isinstance(inp, str):
        text = inp
    if not text:
        return {}
    reqs: dict[str, bool] = {}
    min_raw = _inp.get(text, "MD", "minimize")
    if min_raw and min_raw.strip().split()[0].lower() in ("on", "1", "true", "yes"):
        reqs["supports_fire"] = True
    if _inp.has_section(text, "lambda_scaling") or _inp.has_section(text, "lambda-scaling"):
        reqs["supports_neq"] = True
    if _inp.has_section(text, "PBC"):
        reqs["supports_periodic"] = True
    th_raw = _inp.get(text, "MD", "thermostat")
    if th_raw and th_raw.strip().split()[0].lower() == "langevin":
        reqs["supports_langevin"] = True
    hmr_raw = _inp.get(text, "MD", "hmr")
    if hmr_raw and hmr_raw.strip().split()[0].lower() in ("on", "1", "true", "yes"):
        reqs["supports_hmr"] = True
    rest_raw = _inp.get_any(text, ("MD",), ("rest_scale", "rest-scale"))
    if rest_raw:
        try:
            if float(rest_raw.strip().split()[0]) != 1.0:
                reqs["supports_rest2"] = True
        except ValueError:
            pass
    if _inp.has_section(text, "foreign_lambdas") or _inp.has_section(
        text, "foreign-lambdas"
    ):
        reqs["supports_foreign_work"] = True
    return reqs


class Engine:
    """Engine-agnostic molecular dynamics interface delegating to a discovered backend.

    Example:
        engine = q_engine.Engine("md_0500_0500.inp", backend="auto")
        res = engine.run()
        engine.update_config(lambdas=(0.6, 0.4))
        res2 = engine.run()
    """

    def __init__(
        self,
        inp: Config | str | os.PathLike[str],
        workdir: str | os.PathLike[str] | None = None,
        *,
        backend: str = "auto",
        precision: str = "auto",
        device: int = 0,
        log: str | os.PathLike[str] | None = None,
    ) -> None:
        reqs = _infer_requirements_from_inp(inp)
        desc, resolved_prec = resolve_backend_and_precision(
            backend, precision=precision, require=reqs or None
        )
        self._impl: EngineBackend = desc.engine_factory(
            inp,
            workdir=workdir,
            precision=resolved_prec,
            device=device,
            log=log,
        )

    @classmethod
    def _wrap(cls, impl: EngineBackend) -> Engine:
        obj = object.__new__(cls)
        obj._impl = impl
        return obj

    @classmethod
    def from_inp(
        cls,
        path: str | os.PathLike[str],
        workdir: str | os.PathLike[str] | None = None,
        *,
        backend: str = "auto",
        precision: str = "auto",
        device: int = 0,
        log: str | os.PathLike[str] | None = None,
    ) -> Engine:
        """Construct an `Engine` directly from a Q `.inp` file path."""
        return cls(
            Path(path),
            workdir=workdir,
            backend=backend,
            precision=precision,
            device=device,
            log=log,
        )

    # ---- Lifecycle
    def close(self) -> None:
        self._impl.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def copy(self) -> Engine:
        return Engine._wrap(self._impl.copy())

    # ---- Introspection properties
    @property
    def backend(self) -> str:
        return self._impl.backend

    @property
    def capabilities(self) -> Capabilities:
        return self._impl.capabilities

    @property
    def precision(self) -> str:
        return self._impl.precision

    @property
    def config(self) -> Config:
        return self._impl.config

    @property
    def n_atoms(self) -> int:
        return self._impl.n_atoms

    @property
    def n_states(self) -> int:
        return self._impl.n_states

    @property
    def runs(self) -> int:
        return self._impl.runs

    @property
    def log(self) -> str:
        return self._impl.log

    @property
    def lambdas(self) -> np.ndarray:
        return self._impl.lambdas

    @property
    def temperature(self) -> float:
        return self._impl.temperature

    @property
    def stepsize(self) -> float:
        return self._impl.stepsize

    @property
    def rest_scale(self) -> float:
        return self._impl.rest_scale

    @property
    def foreign_lambdas(self) -> np.ndarray:
        return self._impl.foreign_lambdas

    @property
    def foreign_rest(self) -> np.ndarray:
        return self._impl.foreign_rest

    @property
    def positions(self) -> np.ndarray:
        return self._impl.positions

    @positions.setter
    def positions(self, value: np.ndarray) -> None:
        self._impl.positions = value

    @property
    def velocities(self) -> np.ndarray:
        return self._impl.velocities

    @velocities.setter
    def velocities(self, value: np.ndarray) -> None:
        self._impl.velocities = value

    @property
    def box(self) -> tuple[np.ndarray, np.ndarray] | None:
        return self._impl.box

    @box.setter
    def box(self, value: tuple[np.ndarray, np.ndarray] | None) -> None:
        self._impl.box = value

    @property
    def theta_corr(self) -> np.ndarray:
        return self._impl.theta_corr

    @theta_corr.setter
    def theta_corr(self, value: np.ndarray | None) -> None:
        self._impl.theta_corr = value

    # ---- Dynamics & single-point
    def update_config(self, **changes: Any) -> None:
        self._impl.update_config(**changes)

    def run(self, steps: int | None = None) -> RunResult:
        return self._impl.run(steps=steps)

    def compute(self, istep: int = 0) -> FrameEnergies:
        return self._impl.compute(istep=istep)

    # ---- State & restarts
    def get_state(self) -> State:
        return self._impl.get_state()

    def set_state(self, state: Mapping[str, Any]) -> None:
        self._impl.set_state(state)

    def coordinates(
        self, atoms: Sequence[int] | np.ndarray | None = None
    ) -> np.ndarray:
        return self._impl.coordinates(atoms=atoms)

    def load_restart(self, path: str | os.PathLike[str]) -> None:
        self._impl.load_restart(path)

    def write_restart(self, path: str | os.PathLike[str]) -> Path:
        return self._impl.write_restart(path)


def create_worker_pool(
    config: Config | str | os.PathLike[str],
    n_workers: int,
    *,
    backend: str = "auto",
    precision: str = "auto",
    devices: Sequence[int] | None = None,
    max_concurrent: int | None = None,
    workdir: str | os.PathLike[str] | None = None,
    log_dir: str | os.PathLike[str] | None = None,
) -> WorkerPool:
    """Create a backend-optimal `WorkerPool` of `n_workers` simulation workers."""
    if int(n_workers) < 1:
        raise InputError(f"n_workers must be >= 1, got {n_workers}")
    reqs = _infer_requirements_from_inp(config)
    desc, resolved_prec = resolve_backend_and_precision(
        backend, precision=precision, require=reqs or None
    )
    return desc.worker_pool_factory(
        config,
        int(n_workers),
        precision=resolved_prec,
        devices=devices,
        max_concurrent=max_concurrent,
        workdir=workdir,
        log_dir=log_dir,
    )


__all__ = ["Engine", "create_worker_pool"]
