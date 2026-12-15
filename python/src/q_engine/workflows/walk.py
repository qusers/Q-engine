"""Lambda walk stages and adaptive FEP window helpers on the public `q_engine` API."""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..engine import Engine
from ..errors import InputError
from ..protocol import State
from ..results import RunResult

K_B = 0.0019872041  # kcal / (mol K)


@dataclass(frozen=True)
class Stability:
    stable: bool
    mean: float
    error: float
    drift: float


@dataclass(frozen=True)
class Window:
    lambdas: tuple[float, ...]
    q_energy: np.ndarray
    state: State
    steps: int
    stable: bool
    check: Stability
    foreign_lambdas: tuple[float, ...] = ()
    foreign_work: np.ndarray | None = None


@dataclass(frozen=True)
class Overlap:
    fits: bool
    forward: float
    backward: float
    mismatch: float


@dataclass(frozen=True)
class WalkResult:
    """Outputs of a fixed-schedule `LambdaWalk` / `run_walk` execution."""

    lambdas: tuple[tuple[float, ...], ...]
    results: tuple[RunResult, ...]
    states: tuple[State, ...]
    rest_scales: tuple[float, ...]

    def __len__(self) -> int:
        return len(self.results)

    def __getitem__(self, index: int) -> RunResult:
        return self.results[index]


def block_error(x: Sequence[float] | np.ndarray, segments: int = 5) -> float:
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr) // segments
    means = arr[len(arr) - n * segments :].reshape(segments, n).mean(axis=1)
    return float(means.std(ddof=1) / np.sqrt(segments))


def stability(
    g: Sequence[float] | np.ndarray, error_limit: float = 1.0, segments: int = 5
) -> Stability:
    arr = np.asarray(g, dtype=np.float64)
    if len(arr) < 2 * segments:
        raise InputError(
            f"stability needs at least {2 * segments} frames, got {len(arr)}"
        )
    half = len(arr) // 2
    err = block_error(arr, segments)
    drift = float(arr[half:].mean() - arr[:half].mean())
    stable = err < error_limit and abs(drift) < 2 * error_limit
    return Stability(stable, float(arr.mean()), err, drift)


def _soft_coordinate(lambda2: float | np.ndarray) -> Any:
    clipped = np.clip(lambda2, 0.0, 1.0)
    return clipped ** (1.0 / 6.0) - (1.0 - clipped) ** (1.0 / 6.0)


def _from_soft_coordinate(x: float) -> float:
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if _soft_coordinate(mid) < x else (lo, mid)
    return 0.5 * (lo + hi)


def foreign_targets(
    lambda2: float, reach: float, per_side: int = 3
) -> tuple[float, ...]:
    targets = {float(lambda2)}
    x0 = float(_soft_coordinate(lambda2))
    for end in (max(0.0, lambda2 - reach), min(1.0, lambda2 + reach)):
        x_end = float(_soft_coordinate(end))
        for j in range(1, per_side + 1):
            t = (
                end
                if j == per_side
                else _from_soft_coordinate(x0 + (x_end - x0) * j / per_side)
            )
            if abs(t - lambda2) > 1e-9:
                targets.add(round(t, 9))
    return tuple(sorted(targets))


def work(window: Window, lambdas_to: Sequence[float]) -> np.ndarray:
    q_energy = np.asarray(window.q_energy, dtype=np.float64)
    source = np.asarray(window.lambdas, dtype=np.float64)
    linear = q_energy @ (np.asarray(lambdas_to, dtype=np.float64) - source)
    nodes = np.asarray(getattr(window, "foreign_lambdas", ()), dtype=np.float64)
    if nodes.size == 0 or window.foreign_work is None:
        return linear
    foreign = np.asarray(window.foreign_work, dtype=np.float64)
    if foreign.shape != (len(q_energy), nodes.size):
        raise InputError(
            "window.foreign_work must have shape (n_frames, len(foreign_lambdas))"
        )
    t = float(lambdas_to[1])
    if not nodes[0] - 1e-9 <= t <= nodes[-1] + 1e-9:
        raise InputError(
            f"lambda_2={t:g} is outside foreign windows ({nodes[0]:g}..{nodes[-1]:g})"
        )
    nearest = np.argsort(np.abs(nodes - t), kind="stable")[:3]
    if abs(nodes[nearest[0]] - t) <= 1e-9:
        return foreign[:, nearest[0]]
    x = float(_soft_coordinate(t))
    x_nodes = _soft_coordinate(nodes)
    result = linear.copy()
    for k in nearest:
        weight = np.prod(
            [(x - x_nodes[j]) / (x_nodes[k] - x_nodes[j]) for j in nearest if j != k]
        )
        result += weight * (
            foreign[:, k]
            - q_energy @ (np.array([1.0 - nodes[k], nodes[k]]) - source)
        )
    return result


def _reweight(
    window: Window, lambdas_to: Sequence[float], temperature: float
) -> tuple[float, float]:
    q_energy = np.asarray(window.q_energy, dtype=np.float64)
    du = work(window, lambdas_to) / (K_B * temperature)
    w = np.exp(-(du - du.min()))
    ess = float(w.sum() ** 2 / (len(w) * (w**2).sum()))
    gap = q_energy[:, 0] - q_energy[:, 1]
    return ess, float((w * gap).sum() / w.sum())


def overlap(
    a: Window, b: Window, temperature: float, target: float = 0.5
) -> Overlap:
    if len(a.q_energy) == 0 or len(b.q_energy) == 0:
        raise InputError("overlap needs frames in both windows")
    fwd, gap_at_b = _reweight(a, b.lambdas, temperature)
    bwd, gap_at_a = _reweight(b, a.lambdas, temperature)
    miss_b = gap_at_b - float(np.mean(b.q_energy[:, 0] - b.q_energy[:, 1]))
    miss_a = gap_at_a - float(np.mean(a.q_energy[:, 0] - a.q_energy[:, 1]))
    mismatch = miss_b if abs(miss_b) >= abs(miss_a) else miss_a
    return Overlap(fwd >= target and bwd >= target, fwd, bwd, mismatch)


def pairs(
    windows: Sequence[Window], temperature: float, target: float = 0.5
) -> list[tuple[Window, Window, Overlap]]:
    return [
        (a, b, overlap(a, b, temperature, target))
        for a, b in itertools.pairwise(windows)
    ]


def run_walk(
    engine: Engine,
    lambdas: Sequence[Sequence[float]],
    *,
    steps: int = 1000,
    energy: int = 10,
    equilibration_steps: int = 0,
    rest_scales: Sequence[float] | None = None,
    foreign_neighbors: bool = False,
    out_dir: str | Path | None = None,
    from_midpoint: bool = False,
) -> WalkResult:
    """Walk sequentially across a schedule of lambda windows on `engine`.

    Runs entirely in memory unless `out_dir` is provided (in which case each window's
    binary `.en` file is written if not using REST2/foreign_lambdas).
    """
    windows = tuple(tuple(float(v) for v in w) for w in lambdas)
    if not windows:
        raise InputError("run_walk requires at least one lambda window")
    n = len(windows)
    scales = (
        tuple(1.0 for _ in range(n))
        if rest_scales is None
        else tuple(float(s) for s in rest_scales)
    )
    if len(scales) != n:
        raise InputError(
            f"rest_scales length ({len(scales)}) must match lambdas ({n})"
        )
    if int(steps) < 0 or int(equilibration_steps) < 0:
        raise InputError("steps and equilibration_steps must be >= 0")

    out_path = Path(out_dir) if out_dir is not None else None
    if out_path is not None:
        out_path.mkdir(parents=True, exist_ok=True)

    results_by_idx: dict[int, RunResult] = {}
    states_by_idx: dict[int, State] = {}

    if from_midpoint and n > 2 and len(windows[0]) == 2:
        mid = min(range(n), key=lambda k: abs(windows[k][0] - windows[k][1]))
        orders: tuple[range, ...] = (range(mid, n), range(mid - 1, -1, -1))
    else:
        mid = 0
        orders = (range(n),)

    for order in orders:
        if order and from_midpoint and mid in states_by_idx and order[0] != mid:
            engine.set_state(states_by_idx[mid])
        for idx in order:
            lam = windows[idx]
            scale = scales[idx]
            if int(equilibration_steps) > 0:
                engine.update_config(
                    steps=int(equilibration_steps),
                    lambdas=lam,
                    rest_scale=scale,
                    energy=0,
                    energy_file="",
                    trajectory_file="",
                    final_file="",
                    foreign_lambdas=(),
                )
                engine.run()

            foreign_lams: tuple[float, ...] = ()
            foreign_r: tuple[float, ...] = ()
            if foreign_neighbors and n > 1 and len(lam) == 2:
                nbrs = [j for j in (idx - 1, idx, idx + 1) if 0 <= j < n]
                foreign_lams = tuple(windows[j][1] for j in nbrs)
                foreign_r = tuple(scales[j] for j in nbrs)

            en_file = ""
            if out_path is not None and not foreign_lams and scale == 1.0:
                if len(lam) == 2:
                    fname = f"md_{round(lam[0] * 1000):04d}_{round(lam[1] * 1000):04d}.en"
                else:
                    fname = f"window_{idx:03d}.en"
                en_file = str(out_path / fname)

            engine.update_config(
                steps=int(steps),
                lambdas=lam,
                rest_scale=scale,
                energy=int(energy),
                energy_file=en_file,
                trajectory_file="",
                final_file="",
                foreign_lambdas=foreign_lams,
                foreign_rest=foreign_r,
            )
            res = engine.run()
            results_by_idx[idx] = res
            states_by_idx[idx] = engine.get_state()

    return WalkResult(
        lambdas=windows,
        results=tuple(results_by_idx[i] for i in range(n)),
        states=tuple(states_by_idx[i] for i in range(n)),
        rest_scales=scales,
    )


@dataclass(frozen=True)
class LambdaWalk:
    """Composable `Workflow` stage that runs a sequential lambda walk."""

    lambdas: Sequence[Sequence[float]]
    steps: int = 1000
    energy: int = 10
    equilibration_steps: int = 0
    rest_scales: Sequence[float] | None = None
    foreign_neighbors: bool = False
    out_dir: str | Path | None = None
    from_midpoint: bool = False
    name: str = "lambda_walk"

    def run(self, engine: Engine) -> WalkResult:
        return run_walk(
            engine,
            self.lambdas,
            steps=self.steps,
            energy=self.energy,
            equilibration_steps=self.equilibration_steps,
            rest_scales=self.rest_scales,
            foreign_neighbors=self.foreign_neighbors,
            out_dir=self.out_dir,
            from_midpoint=self.from_midpoint,
        )


__all__ = [
    "K_B",
    "LambdaWalk",
    "Overlap",
    "Stability",
    "WalkResult",
    "Window",
    "block_error",
    "foreign_targets",
    "overlap",
    "pairs",
    "run_walk",
    "stability",
    "work",
]
