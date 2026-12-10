"""rustFEP from Python: Q's FEP molecular dynamics with the system kept in memory.

    import rustfep
    engine = rustfep.Engine("md_0500_0500.inp")
    result = engine.run()                    # RunResult: energies as numpy arrays
    engine.update_config(lambdas=(0.6, 0.4))
    result = engine.run()                    # continues from the current state
    report = rustfep.qfep("qfep.inp", {"md_0500_0500.en": result})

See docs/python-api.md in the rustFEP repository.
"""

from . import _native, hrex
from ._native import METAL_AVAILABLE, Q_REVISION, fast, set_fast, set_threads, threads
from .energy import (ENERGY_AND_TEMPERATURE_NAMES, Q_TERM_NAMES, RECORD_FIELDS, SYSTEM_TERM_NAMES,
                     FrameEnergies, RunResult, foreign_bar, read_energy_file, table_columns)
from .engine import Engine
from .qfep import QfepError, qfep

__version__ = "0.1.0"

__all__ = [
    "Engine", "RunResult", "FrameEnergies", "hrex", "qfep", "QfepError", "read_energy_file",
    "table_columns", "foreign_bar", "set_threads", "threads", "set_fast", "fast", "Q_REVISION",
    "METAL_AVAILABLE", "ENERGY_AND_TEMPERATURE_NAMES", "SYSTEM_TERM_NAMES", "Q_TERM_NAMES", "RECORD_FIELDS",
]
