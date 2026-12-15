"""Backend capability descriptors, State contract, and Engine/WorkerPool protocols."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypedDict, runtime_checkable

import numpy as np

if TYPE_CHECKING:
    from typing import Self

    from .config import Config
    from .results import FrameEnergies, RunResult

DeviceKind = Literal["cpu", "metal", "cuda", "hip"]
EngineFamily = Literal["rust", "qgpu"]
Precision = Literal["double", "spfp"]

VALID_PRECISIONS: frozenset[str] = frozenset({"double", "spfp"})


@dataclass(frozen=True)
class Capabilities:
    """Introspectable capability summary for a discovered backend."""

    name: str
    engine_family: EngineFamily
    device_kind: DeviceKind
    available: bool
    unavailable_reason: str | None = None
    precisions: frozenset[Precision] = frozenset({"double"})
    default_precision: Precision = "double"
    supports_fire: bool = False
    supports_hmr: bool = False
    supports_rest2: bool = False
    supports_foreign_work: bool = False
    supports_neq: bool = False
    # Extended introspection flags (all default False for forward compatibility)
    supports_periodic: bool = False
    supports_langevin: bool = False
    supports_compute: bool = False
    supports_in_memory_energy: bool = False
    supports_in_process_copy: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.precisions, frozenset):
            object.__setattr__(self, "precisions", frozenset(self.precisions))
        if not self.available:
            if not self.unavailable_reason or not self.unavailable_reason.strip():
                raise ValueError(
                    f"Unavailable backend {self.name!r} must set a non-empty unavailable_reason"
                )
        else:
            if not self.precisions:
                raise ValueError(
                    f"Available backend {self.name!r} must declare at least one precision"
                )
            if self.default_precision not in self.precisions:
                raise ValueError(
                    f"Backend {self.name!r} default_precision={self.default_precision!r} "
                    f"is not in precisions={sorted(self.precisions)}"
                )


class State(TypedDict):
    """Canonical simulation state dictionary returned by `get_state()`."""

    coords: np.ndarray  # (n_atoms, 3), float64, A
    velocities: np.ndarray  # (n_atoms, 3), float64, A / Q_time_unit
    box: tuple[np.ndarray, np.ndarray] | None  # None (sphere) or (lengths (3,), centre (3,))
    theta_corr: np.ndarray  # (n_shells,), float64 -- ALWAYS 1D ndarray, NEVER None


@runtime_checkable
class EngineBackend(Protocol):
    """Unified simulation engine protocol implemented by every backend adapter."""

    def close(self) -> None: ...
    def __enter__(self) -> Self: ...
    def __exit__(self, *exc: object) -> None: ...
    def copy(self) -> EngineBackend: ...

    @property
    def backend(self) -> str: ...
    @property
    def capabilities(self) -> Capabilities: ...
    @property
    def precision(self) -> str: ...
    @property
    def config(self) -> Config: ...
    @property
    def n_atoms(self) -> int: ...
    @property
    def n_states(self) -> int: ...
    @property
    def runs(self) -> int: ...
    @property
    def log(self) -> str: ...
    @property
    def lambdas(self) -> np.ndarray: ...
    @property
    def temperature(self) -> float: ...
    @property
    def stepsize(self) -> float: ...
    @property
    def rest_scale(self) -> float: ...
    @property
    def foreign_lambdas(self) -> np.ndarray: ...
    @property
    def foreign_rest(self) -> np.ndarray: ...

    @property
    def positions(self) -> np.ndarray: ...
    @positions.setter
    def positions(self, value: np.ndarray) -> None: ...
    @property
    def velocities(self) -> np.ndarray: ...
    @velocities.setter
    def velocities(self, value: np.ndarray) -> None: ...
    @property
    def box(self) -> tuple[np.ndarray, np.ndarray] | None: ...
    @box.setter
    def box(self, value: tuple[np.ndarray, np.ndarray] | None) -> None: ...
    @property
    def theta_corr(self) -> np.ndarray: ...
    @theta_corr.setter
    def theta_corr(self, value: np.ndarray | None) -> None: ...

    def update_config(self, **changes: Any) -> None: ...
    def run(self, steps: int | None = None) -> RunResult: ...
    def compute(self, istep: int = 0) -> FrameEnergies: ...

    def get_state(self) -> State: ...
    def set_state(self, state: Mapping[str, Any]) -> None: ...
    def coordinates(
        self, atoms: Sequence[int] | np.ndarray | None = None
    ) -> np.ndarray: ...
    def load_restart(self, path: str | os.PathLike[str]) -> None: ...
    def write_restart(self, path: str | os.PathLike[str]) -> Path: ...


@runtime_checkable
class AsyncWorker(Protocol):
    """One addressable simulation worker inside a WorkerPool."""

    @property
    def config(self) -> Config: ...
    @property
    def n_atoms(self) -> int: ...
    @property
    def n_states(self) -> int: ...

    def update_config(self, **changes: Any) -> None: ...
    def set_state(self, state: Mapping[str, Any]) -> None: ...
    def get_state(self) -> State: ...
    def load_restart(self, path: str | os.PathLike[str]) -> None: ...
    def coordinates(
        self, atoms: Sequence[int] | np.ndarray | None = None
    ) -> np.ndarray: ...
    def run(self, steps: int | None = None) -> Future[RunResult]: ...
    def close(self) -> None: ...


@runtime_checkable
class WorkerPool(Protocol):
    """Managed collection of N workers sharing a backend-optimal execution strategy."""

    @property
    def backend(self) -> str: ...
    @property
    def precision(self) -> str: ...
    @property
    def workers(self) -> Sequence[AsyncWorker]: ...

    def __len__(self) -> int: ...
    def __getitem__(self, index: int) -> AsyncWorker: ...
    def __iter__(self) -> Iterator[AsyncWorker]: ...
    def __enter__(self) -> Self: ...
    def __exit__(self, *exc: object) -> None: ...

    def submit_all(self, steps: int | None = None) -> list[Future[RunResult]]: ...
    def run_all(self, steps: int | None = None) -> list[RunResult]: ...
    def close(self) -> None: ...


@dataclass(frozen=True)
class BackendDescriptor:
    """Registration record returned by a `q_engine.backends` entry point."""

    capabilities: Capabilities
    engine_factory: Callable[..., EngineBackend]
    worker_pool_factory: Callable[..., WorkerPool]
    priority: int = 50
    parse_inp: Callable[[str], dict[str, Any]] | None = None
    resolve_config: Callable[..., dict[str, Any]] | None = None

    @property
    def name(self) -> str:
        return self.capabilities.name

    @property
    def available(self) -> bool:
        return self.capabilities.available


__all__ = [
    "VALID_PRECISIONS",
    "AsyncWorker",
    "BackendDescriptor",
    "Capabilities",
    "DeviceKind",
    "EngineBackend",
    "EngineFamily",
    "Precision",
    "State",
    "WorkerPool",
]
