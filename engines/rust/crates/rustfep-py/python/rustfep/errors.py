"""QGPU-compatible exceptions for rustFEP.

`InputError` inherits from both `QgpuError` and `ValueError`, so callers
catching either QGPU's `InputError`/`QgpuError` or Python's `ValueError`
handle invalid inputs, settings, stages and states.
"""


class QgpuError(RuntimeError):
    """Base class for errors raised by the native engine."""


class InputError(QgpuError, ValueError):
    """Invalid input: files, settings, stages or state."""


class ConstraintError(QgpuError):
    """A constraint solver (SHAKE/LINCS/SETTLE) failed."""


class CudaError(QgpuError):
    """A CUDA call failed (defined for QGPU compatibility; never raised)."""


_CONSTRAINT_MARKERS = (
    "shake failure",
    "Shake failed:",
    "LINCS failed",
    "LINCS maximum relative constraint error",
    "Initial LINCS projection failed",
    "SETTLE failed",
    "constraints sharing atoms did not converge together in FIRE",
)


def _wrap_runtime(err: RuntimeError) -> QgpuError:
    msg = str(err)
    if any(marker in msg for marker in _CONSTRAINT_MARKERS):
        return ConstraintError(msg)
    return QgpuError(msg)
