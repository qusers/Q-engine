"""Composable simulation workflow stages built strictly on the public `q_engine` API."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from .. import _inp
from ..engine import Engine
from ..errors import InputError, UnsupportedCapabilityError
from ..protocol import State
from ..results import RunResult


@runtime_checkable
class Stage(Protocol):
    """Protocol for composable `Workflow` stages."""

    name: str

    def run(self, engine: Engine) -> Any: ...


@dataclass(frozen=True)
class Minimize:
    """FIRE energy minimization stage (requires `capabilities.supports_fire`)."""

    steps: int = 500
    stepsize: float | None = None
    output: int | None = None
    name: str = "minimize"

    def run(self, engine: Engine) -> RunResult:
        if int(self.steps) < 0:
            raise InputError(f"Minimize steps must be >= 0, got {self.steps}")
        if not engine.capabilities.supports_fire:
            raise UnsupportedCapabilityError(
                f"Backend {engine.backend!r} does not support FIRE energy minimization"
            )
        updates: dict[str, Any] = {"steps": int(self.steps)}
        if self.stepsize is not None:
            updates["stepsize"] = float(self.stepsize)
        if self.output is not None:
            updates["output"] = int(self.output)

        if engine.config.is_minimizing:
            engine.update_config(**updates)
            return engine.run()

        # Run FIRE via a sibling Engine configured with [MD] minimize on, then copy
        # minimized coordinates back to the caller's Engine without mutating its MD settings.
        state = engine.get_state()
        base_text = engine.config.to_inp_text()
        min_text = _inp.set_key(base_text, "MD", "minimize", "on")
        min_cfg = engine.config.replace(
            steps=int(self.steps),
            stepsize=self.stepsize if self.stepsize is not None else engine.config.stepsize,
            output=self.output if self.output is not None else engine.config.output,
            initial_temperature=engine.temperature,
            seed=1,
            energy=0,
            energy_file="",
            trajectory=0,
            trajectory_file="",
            final_file="",
            _base_text=min_text,
            _memory_restart=False,
        )
        with Engine(
            min_cfg,
            backend=engine.backend,
            precision=engine.precision,
        ) as min_eng:
            min_eng.set_state(state)
            res = min_eng.run()
            minimized = min_eng.get_state()
        engine.set_state({"coords": minimized["coords"]})
        return res


@dataclass(frozen=True)
class Equilibrate:
    """Thermal / lambda equilibration MD stage."""

    steps: int = 1000
    temperature: float | None = None
    stepsize: float | None = None
    bath_coupling: float | None = None
    lambdas: tuple[float, ...] | None = None
    rest_scale: float | None = None
    output: int | None = None
    energy: int = 0
    energy_file: str = ""
    trajectory: int = 0
    trajectory_file: str = ""
    final_file: str = ""
    extra: dict[str, Any] = field(default_factory=dict)
    name: str = "equilibrate"

    def run(self, engine: Engine) -> RunResult:
        if int(self.steps) < 0:
            raise InputError(f"Equilibrate steps must be >= 0, got {self.steps}")
        updates: dict[str, Any] = {
            "steps": int(self.steps),
            "energy": int(self.energy),
            "energy_file": self.energy_file,
            "trajectory": int(self.trajectory),
            "trajectory_file": self.trajectory_file,
            "final_file": self.final_file,
        }
        if self.temperature is not None:
            updates["temperature"] = float(self.temperature)
        if self.stepsize is not None:
            updates["stepsize"] = float(self.stepsize)
        if self.bath_coupling is not None:
            updates["bath_coupling"] = float(self.bath_coupling)
        if self.lambdas is not None:
            updates["lambdas"] = tuple(float(x) for x in self.lambdas)
        if self.rest_scale is not None:
            updates["rest_scale"] = float(self.rest_scale)
        if self.output is not None:
            updates["output"] = int(self.output)
        updates.update(self.extra)
        engine.update_config(**updates)
        return engine.run()


@dataclass(frozen=True)
class Production:
    """Production MD stage collecting energies and optional foreign work."""

    steps: int = 5000
    energy: int = 10
    temperature: float | None = None
    stepsize: float | None = None
    lambdas: tuple[float, ...] | None = None
    foreign_lambdas: tuple[float, ...] | None = None
    rest_scale: float | None = None
    foreign_rest: tuple[float, ...] | None = None
    output: int | None = None
    energy_file: str = ""
    trajectory: int | None = None
    trajectory_file: str | None = None
    final_file: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    name: str = "production"

    def run(self, engine: Engine) -> RunResult:
        if int(self.steps) < 0:
            raise InputError(f"Production steps must be >= 0, got {self.steps}")
        updates: dict[str, Any] = {
            "steps": int(self.steps),
            "energy": int(self.energy),
            "energy_file": self.energy_file,
        }
        if self.temperature is not None:
            updates["temperature"] = float(self.temperature)
        if self.stepsize is not None:
            updates["stepsize"] = float(self.stepsize)
        if self.lambdas is not None:
            updates["lambdas"] = tuple(float(x) for x in self.lambdas)
        if self.foreign_lambdas is not None:
            updates["foreign_lambdas"] = tuple(float(x) for x in self.foreign_lambdas)
        if self.rest_scale is not None:
            updates["rest_scale"] = float(self.rest_scale)
        if self.foreign_rest is not None:
            updates["foreign_rest"] = tuple(float(x) for x in self.foreign_rest)
        if self.output is not None:
            updates["output"] = int(self.output)
        if self.trajectory is not None:
            updates["trajectory"] = int(self.trajectory)
        if self.trajectory_file is not None:
            updates["trajectory_file"] = self.trajectory_file
        if self.final_file is not None:
            updates["final_file"] = self.final_file
        updates.update(self.extra)
        engine.update_config(**updates)
        return engine.run()


@dataclass(frozen=True)
class WorkflowResult:
    """Collected outputs from executing a `Workflow` pipeline."""

    stages: tuple[tuple[str, Any], ...]
    final_state: State

    @property
    def results(self) -> dict[str, Any]:
        return {name: res for name, res in self.stages}

    def __getitem__(self, key: str | int) -> Any:
        if isinstance(key, int):
            return self.stages[key][1]
        for name, res in reversed(self.stages):
            if name == key:
                return res
        raise KeyError(key)


class Workflow:
    """Composable sequence of stages executed sequentially on a `q_engine.Engine`."""

    def __init__(self, stages: Sequence[Stage] = ()) -> None:
        self._stages: list[Stage] = list(stages)

    @property
    def stages(self) -> tuple[Stage, ...]:
        return tuple(self._stages)

    def add(self, stage: Stage) -> Workflow:
        """Append a stage and return self for chaining."""
        self._stages.append(stage)
        return self

    def run(self, engine: Engine) -> WorkflowResult:
        """Execute every stage in order on `engine` and return a `WorkflowResult`."""
        outputs: list[tuple[str, Any]] = []
        for idx, stage in enumerate(self._stages):
            stage_name = getattr(stage, "name", f"stage_{idx}")
            res = stage.run(engine)
            outputs.append((stage_name, res))
        return WorkflowResult(stages=tuple(outputs), final_state=engine.get_state())


__all__ = [
    "Equilibrate",
    "Minimize",
    "Production",
    "Stage",
    "Workflow",
    "WorkflowResult",
]
