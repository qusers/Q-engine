"""Entry-point discovery, fallback probing, and backend selection registry."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from importlib.metadata import entry_points
from importlib.util import find_spec
from typing import Any

from .errors import BackendUnavailableError, InputError, UnsupportedCapabilityError
from .protocol import (
    VALID_PRECISIONS,
    BackendDescriptor,
    Capabilities,
    DeviceKind,
    EngineFamily,
    Precision,
)

ENTRY_POINT_GROUP = "q_engine.backends"

_DISCOVERED: dict[str, BackendDescriptor] | None = None
_REGISTERED: dict[str, BackendDescriptor] = {}


def _unavailable_factory(name: str, reason: str) -> Callable[..., Any]:
    def _fail(*_args: Any, **_kwargs: Any) -> Any:
        raise BackendUnavailableError(f"Backend {name!r} is unavailable: {reason}")

    return _fail


def _make_unavailable_descriptor(
    name: str,
    reason: str,
    *,
    engine_family: EngineFamily = "rust",
    device_kind: DeviceKind = "cpu",
    priority: int = 0,
) -> BackendDescriptor:
    caps = Capabilities(
        name=name,
        engine_family=engine_family,
        device_kind=device_kind,
        available=False,
        unavailable_reason=reason,
    )
    fail = _unavailable_factory(name, reason)
    return BackendDescriptor(
        capabilities=caps,
        engine_factory=fail,
        worker_pool_factory=fail,
        priority=priority,
    )


def _ingest_descriptors(
    target: dict[str, BackendDescriptor],
    produced: Sequence[BackendDescriptor] | Mapping[str, BackendDescriptor],
) -> None:
    items = produced.values() if isinstance(produced, Mapping) else produced
    for desc in items:
        if not isinstance(desc, BackendDescriptor):
            raise TypeError(
                f"Backend factory must return BackendDescriptor items, got {type(desc).__name__}"
            )
        target[desc.name] = desc


def _discover_backends() -> dict[str, BackendDescriptor]:
    global _DISCOVERED
    if _DISCOVERED is not None:
        return _DISCOVERED

    found: dict[str, BackendDescriptor] = {}

    # 1. Standard Python entry_points discovery
    try:
        eps = entry_points(group=ENTRY_POINT_GROUP)
    except (ImportError, OSError, RuntimeError, ValueError):
        eps = ()  # type: ignore[assignment]

    for ep in eps:
        try:
            factory = ep.load()
            _ingest_descriptors(found, factory())
        except (ImportError, OSError, RuntimeError) as exc:
            reason = f"{type(exc).__name__}: {exc}"
            ep_name = ep.name
            if ep_name not in found:
                family: EngineFamily = (
                    "qgpu"
                    if "qgpu" in ep_name or "cuda" in ep_name or "hip" in ep_name
                    else "rust"
                )
                device: DeviceKind = (
                    "cuda"
                    if "cuda" in ep_name
                    else "hip"
                    if "hip" in ep_name or "rocm" in ep_name
                    else "metal"
                    if "metal" in ep_name
                    else "cpu"
                )
                found[ep_name] = _make_unavailable_descriptor(
                    ep_name, reason, engine_family=family, device_kind=device
                )

    # 2. Built-in fallback discovery for editable/dev environments without installed
    #    entry-point metadata (e.g., rustfep or qgpu importable directly on sys.path).
    if "rust-cpu" not in found and find_spec("rustfep") is not None:
        try:
            from .backends import rust as _rust_backend

            _ingest_descriptors(found, _rust_backend.get_backends())
        except (ImportError, OSError, RuntimeError) as exc:
            reason = f"{type(exc).__name__}: {exc}"
            found["rust-cpu"] = _make_unavailable_descriptor(
                "rust-cpu",
                reason,
                engine_family="rust",
                device_kind="cpu",
                priority=50,
            )

    if (
        "cuda" not in found
        and "hip" not in found
        and find_spec("qgpu") is not None
    ):
        try:
            from .backends import qgpu as _qgpu_backend

            _ingest_descriptors(found, _qgpu_backend.get_backends())
        except (ImportError, OSError, RuntimeError) as exc:
            reason = f"{type(exc).__name__}: {exc}"
            found["cuda"] = _make_unavailable_descriptor(
                "cuda",
                reason,
                engine_family="qgpu",
                device_kind="cuda",
                priority=100,
            )

    _DISCOVERED = found
    return _DISCOVERED


def _all_descriptors() -> dict[str, BackendDescriptor]:
    merged = dict(_discover_backends())
    merged.update(_REGISTERED)
    return merged


def _sorted_descriptors(
    descriptors: Mapping[str, BackendDescriptor],
) -> list[BackendDescriptor]:
    return sorted(
        descriptors.values(),
        key=lambda d: (-int(d.priority), d.name),
    )


def register_backend(
    descriptor: BackendDescriptor,
    *,
    replace: bool = False,
) -> None:
    """Register a `BackendDescriptor` programmatically (for tests and custom backends)."""
    if not isinstance(descriptor, BackendDescriptor):
        raise TypeError(
            f"Expected BackendDescriptor, got {type(descriptor).__name__}"
        )
    if not replace and descriptor.name in _all_descriptors():
        raise InputError(
            f"Backend {descriptor.name!r} is already registered; pass replace=True to override"
        )
    _REGISTERED[descriptor.name] = descriptor


def clear_registry_cache() -> None:
    """Reset cached entry-point discovery and programmatic registrations."""
    global _DISCOVERED
    _DISCOVERED = None
    _REGISTERED.clear()


def available_backends(
    *, include_unavailable: bool = False
) -> dict[str, Capabilities]:
    """Return discovered backends mapped to `Capabilities`, ordered by descending priority."""
    ordered = _sorted_descriptors(_all_descriptors())
    result: dict[str, Capabilities] = {}
    for desc in ordered:
        if include_unavailable or desc.available:
            result[desc.name] = desc.capabilities
    return result


def _missing_requirements(
    caps: Capabilities, require: Mapping[str, object] | None
) -> list[str]:
    if not require:
        return []
    missing: list[str] = []
    for attr, expected in require.items():
        if not hasattr(caps, attr):
            raise InputError(f"Unknown capability requirement: {attr!r}")
        actual = getattr(caps, attr)
        if isinstance(expected, bool):
            if expected and not bool(actual):
                missing.append(attr)
            elif not expected and bool(actual):
                missing.append(f"{attr}=False")
        elif actual != expected:
            missing.append(f"{attr}={expected!r} (got {actual!r})")
    return missing


def resolve_backend_and_precision(
    name: str = "auto",
    *,
    precision: str = "auto",
    require: Mapping[str, object] | None = None,
) -> tuple[BackendDescriptor, Precision]:
    """Resolve `(BackendDescriptor, resolved_precision)` according to protocol rules."""
    # Step 1: Apply environment overrides when caller leaves choice as "auto"
    effective_name = name.strip() if isinstance(name, str) else name
    effective_precision = precision.strip() if isinstance(precision, str) else precision

    if effective_name == "auto":
        env_backend = os.environ.get("Q_ENGINE_BACKEND", "").strip()
        if env_backend:
            effective_name = env_backend

    if effective_precision == "auto":
        env_prec = os.environ.get("Q_ENGINE_PRECISION", "").strip()
        if env_prec:
            effective_precision = env_prec

    # Step 2: Validate precision strictly before selection
    if effective_precision != "auto" and effective_precision not in VALID_PRECISIONS:
        raise InputError(
            f"precision must be 'auto' or one of {sorted(VALID_PRECISIONS)}, "
            f"got {effective_precision!r}"
        )

    all_descs = _all_descriptors()

    # Step 3: Explicit backend request
    if effective_name != "auto":
        if effective_name not in all_descs:
            registered = sorted(all_descs)
            raise BackendUnavailableError(
                f"Backend {effective_name!r} is not registered "
                f"(registered backends: {registered})"
            )
        desc = all_descs[effective_name]
        caps = desc.capabilities
        if not caps.available:
            raise BackendUnavailableError(
                f"Backend {effective_name!r} is unavailable: {caps.unavailable_reason}"
            )
        if effective_precision == "auto":
            resolved_prec: Precision = caps.default_precision
        else:
            if effective_precision not in caps.precisions:
                supported = ", ".join(repr(p) for p in sorted(caps.precisions))
                raise UnsupportedCapabilityError(
                    f"Backend {effective_name!r} supports precisions {{{supported}}}, "
                    f"not {effective_precision!r}; pass precision='auto' or "
                    f"precision={caps.default_precision!r}"
                )
            resolved_prec = effective_precision  # type: ignore[assignment]

        missing = _missing_requirements(caps, require)
        if missing:
            raise UnsupportedCapabilityError(
                f"Backend {effective_name!r} does not satisfy required capabilities: "
                f"{', '.join(missing)}"
            )
        return desc, resolved_prec

    # Step 4: Automatic backend selection ("auto")
    available = [d for d in _sorted_descriptors(all_descs) if d.available]
    if not available:
        reasons = [
            f"{d.name} ({d.capabilities.unavailable_reason})"
            for d in _sorted_descriptors(all_descs)
        ]
        summary = "; ".join(reasons) if reasons else "no backend packages installed"
        raise BackendUnavailableError(
            f"No Q-engine backend is available: {summary}"
        )

    candidates = available
    if effective_precision != "auto":
        candidates = [
            d for d in candidates if effective_precision in d.capabilities.precisions
        ]
        if not candidates:
            detail = ", ".join(
                f"{d.name}: {sorted(d.capabilities.precisions)}" for d in available
            )
            raise UnsupportedCapabilityError(
                f"No available backend supports precision {effective_precision!r} "
                f"(available backends: {detail})"
            )

    if require:
        matching = [
            d for d in candidates if not _missing_requirements(d.capabilities, require)
        ]
        if not matching:
            needed = ", ".join(f"{k}={v!r}" for k, v in require.items())
            raise UnsupportedCapabilityError(
                f"No available backend satisfies required capabilities ({needed}); "
                f"checked {[d.name for d in candidates]}"
            )
        candidates = matching

    selected = candidates[0]
    resolved_prec = (
        selected.capabilities.default_precision
        if effective_precision == "auto"
        else effective_precision  # type: ignore[assignment]
    )
    return selected, resolved_prec


def get_backend(
    name: str = "auto",
    *,
    precision: str = "auto",
    require: Mapping[str, object] | None = None,
) -> BackendDescriptor:
    """Resolve and return the selected `BackendDescriptor`."""
    desc, _ = resolve_backend_and_precision(name, precision=precision, require=require)
    return desc


def best_inp_parser() -> Callable[[str], dict[str, Any]] | None:
    """Return a native `parse_inp` callable from an available backend, if any."""
    for desc in _sorted_descriptors(_all_descriptors()):
        if desc.available and desc.parse_inp is not None:
            return desc.parse_inp
    return None


__all__ = [
    "ENTRY_POINT_GROUP",
    "available_backends",
    "best_inp_parser",
    "clear_registry_cache",
    "get_backend",
    "register_backend",
    "resolve_backend_and_precision",
]
