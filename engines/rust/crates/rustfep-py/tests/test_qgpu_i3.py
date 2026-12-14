"""Negative controls for the I3 production checkpoint reader."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


SCRIPT = Path(__file__).resolve().parents[3] / "scripts/qgpu/run_qgpu_hrex_t15.py"
spec = importlib.util.spec_from_file_location("i3", SCRIPT)
i3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(i3)


def _windows(lambdas, states, rest):
    windows = [SimpleNamespace(lam=lam, scale=1.0) for lam in lambdas]
    for i, scale in enumerate(rest, 1):
        windows.insert(0, SimpleNamespace(lam=i * 1e-6, scale=scale))
        windows.append(SimpleNamespace(lam=1 - i * 1e-6, scale=scale))
    return windows, states


def _check(result):
    i3._verify_result(result, 3, (0.8,), 5, 20, _windows)


def _complete():
    # A single successful swap on the first attempt at pair 0.
    replica = np.tile(np.arange(5), (6, 1))
    replica[1:, :2] = [1, 0]
    return SimpleNamespace(
        windows=_windows([0, 0.5, 1], [], (0.8,))[0],
        work_up=np.ones((4, 10)), work_down=-np.ones((4, 10)),
        tried=np.array([3, 2, 3, 2]), accepted=np.array([1, 0, 0, 0]),
        acceptance=np.array([1 / 3, 0, 0, 0]), replica=replica,
    )


def test_i3_requires_complete_production():
    _check(_complete())
    for field, invalid in (
        ("work_up", np.ones((4, 9))), ("work_down", np.full((4, 10), np.inf)),
        ("windows", _complete().windows[1:]), ("replica", _complete().replica[:-1]),
        ("accepted", np.ones(4)), ("tried", np.full(4, 2)), ("acceptance", np.full(4, np.nan)),
    ):
        result = _complete()
        setattr(result, field, invalid)
        with pytest.raises(ValueError):
            _check(result)
    result = _complete()
    result.windows[-1].scale = 1.0
    with pytest.raises(ValueError, match="branches"):
        _check(result)
    result = _complete()
    result.replica[2, -2:] = [4, 3]  # pair 3 can swap at cycle 1 but not 2
    with pytest.raises(ValueError, match="transitions"):
        _check(result)


def test_i3_refuses_to_reuse_a_stage(tmp_path):
    edge = tmp_path / "edge"
    edge.mkdir()
    for name in ("dualtop.top", "FEP1.fep", "md_0500_0500.inp"):
        (edge / name).write_text(name)
    stage = tmp_path / "stage"
    i3._stage_inputs(edge, stage)
    with pytest.raises(FileExistsError):
        i3._stage_inputs(edge, stage)
