"""Unified engine-agnostic Python frontend for Q-engine molecular dynamics.

    import q_engine

    print(q_engine.available_backends())
    with q_engine.Engine("run.inp", backend="auto") as engine:
        result = engine.run()
"""

from __future__ import annotations

from . import analysis, workflows
from .config import FIXED, Config
from .engine import Engine, create_worker_pool
from .errors import (
    BackendUnavailableError,
    ConstraintError,
    DeviceError,
    InputError,
    QEngineError,
    QfepError,
    UnsupportedCapabilityError,
    WorkerDiedError,
)
from .protocol import (
    AsyncWorker,
    BackendDescriptor,
    Capabilities,
    DeviceKind,
    EngineBackend,
    EngineFamily,
    Precision,
    State,
    WorkerPool,
)
from .registry import (
    available_backends,
    clear_registry_cache,
    get_backend,
    register_backend,
)
from .restraints import (
    AngRestraint,
    Coord,
    DistRestraint,
    PosRestraint,
    SeqRestraint,
    WallRestraint,
)
from .results import FrameEnergies, RunResult

__version__ = "0.1.0"

__all__ = [
    "FIXED",
    "AngRestraint",
    "AsyncWorker",
    "BackendDescriptor",
    "BackendUnavailableError",
    "Capabilities",
    "Config",
    "ConstraintError",
    "Coord",
    "DeviceError",
    "DeviceKind",
    "DistRestraint",
    "Engine",
    "EngineBackend",
    "EngineFamily",
    "FrameEnergies",
    "InputError",
    "PosRestraint",
    "Precision",
    "QEngineError",
    "QfepError",
    "RunResult",
    "SeqRestraint",
    "State",
    "UnsupportedCapabilityError",
    "WallRestraint",
    "WorkerDiedError",
    "WorkerPool",
    "__version__",
    "analysis",
    "available_backends",
    "clear_registry_cache",
    "create_worker_pool",
    "get_backend",
    "register_backend",
    "workflows",
]
