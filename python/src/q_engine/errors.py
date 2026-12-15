"""Typed exception hierarchy for `q_engine`."""

from __future__ import annotations


class QEngineError(RuntimeError):
    """Base class for all Q-engine errors."""


class InputError(QEngineError, ValueError):
    """Invalid input: files, .inp syntax, config values, stages, or state shapes/NaNs."""


class ConstraintError(QEngineError):
    """SHAKE / LINCS / SETTLE / FIRE constraint convergence failure."""


class BackendUnavailableError(QEngineError):
    """Requested backend is not installed, has no usable device, or runtime is unavailable."""


class UnsupportedCapabilityError(QEngineError):
    """Backend is available, but lacks the requested precision or feature."""


class DeviceError(QEngineError):
    """Native GPU or device runtime failure (CUDA / HIP / Metal)."""


class WorkerDiedError(QEngineError):
    """Worker subprocess crashed or closed its IPC pipe unexpectedly."""


class QfepError(QEngineError):
    """`qfep` analysis failure; `.output` carries any partial report produced before failure."""

    def __init__(self, message: str, output: str = "") -> None:
        super().__init__(message)
        self.output = output


__all__ = [
    "BackendUnavailableError",
    "ConstraintError",
    "DeviceError",
    "InputError",
    "QEngineError",
    "QfepError",
    "UnsupportedCapabilityError",
    "WorkerDiedError",
]
