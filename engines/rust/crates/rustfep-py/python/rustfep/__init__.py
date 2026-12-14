"""rustFEP from Python: Q's FEP molecular dynamics with the system kept in memory.

    import rustfep
    engine = rustfep.Engine("md_0500_0500.inp")
    result = engine.run()                    # RunResult: energies as numpy arrays
    engine.update_config(lambdas=(0.6, 0.4))
    result = engine.run()                    # continues from the current state
    report = rustfep.qfep("qfep.inp", {"md_0500_0500.en": result})

See docs/python-api.md in the rustFEP repository.
"""

from . import _native, hrex, qgpu_compat
from ._native import METAL_AVAILABLE, Q_REVISION, fast, threads
from .config import FIXED, Config
from .energy import (
    ENERGY_AND_TEMPERATURE_NAMES,
    Q_TERM_NAMES,
    RECORD_FIELDS,
    SYSTEM_TERM_NAMES,
    FrameEnergies,
    RunResult,
    foreign_bar,
    read_energy_file,
    table_columns,
)
from .engine import Engine
from .errors import ConstraintError, CudaError, InputError, QgpuError
from .qfep import QfepError, qfep
from .restraints import (
    AngRestraint,
    Coord,
    DistRestraint,
    PosRestraint,
    SeqRestraint,
    WallRestraint,
)

__version__ = "0.1.0"


def set_threads(n: int) -> None:
    """Set the thread count before the first run (process-wide)."""
    try:
        _native.set_threads(n)
    except ValueError as e:
        raise InputError(str(e)) from None
    except RuntimeError as e:
        raise QgpuError(str(e)) from None


def set_fast(enabled: bool) -> None:
    """Select the fast (block-ordered sums) or exact (serial Q order) mode before the first run."""
    try:
        _native.set_fast(enabled)
    except ValueError as e:
        raise InputError(str(e)) from None
    except RuntimeError as e:
        raise QgpuError(str(e)) from None


__all__ = [
    "Engine",
    "Config",
    "FIXED",
    "RunResult",
    "FrameEnergies",
    "hrex",
    "qgpu_compat",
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
    "qfep",
    "QfepError",
    "read_energy_file",
    "table_columns",
    "foreign_bar",
    "set_threads",
    "threads",
    "set_fast",
    "fast",
    "Q_REVISION",
    "METAL_AVAILABLE",
    "ENERGY_AND_TEMPERATURE_NAMES",
    "SYSTEM_TERM_NAMES",
    "Q_TERM_NAMES",
    "RECORD_FIELDS",
]
