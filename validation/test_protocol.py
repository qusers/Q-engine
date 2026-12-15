"""Protocol, registry, capability selection, and mock QGPU adapter unit tests."""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace as dc_replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import q_engine
from q_engine import (
    BackendDescriptor,
    BackendUnavailableError,
    Capabilities,
    Config,
    Coord,
    DistRestraint,
    InputError,
    PosRestraint,
    RunResult,
    UnsupportedCapabilityError,
    available_backends,
    clear_registry_cache,
    get_backend,
    register_backend,
)
from q_engine.backends.qgpu import (
    QgpuEngineAdapter,
    read_q_restart,
    write_q_restart,
)
from q_engine.errors import ConstraintError, DeviceError, QEngineError
from q_engine.registry import resolve_backend_and_precision

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(autouse=True)
def _clean_registry(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("Q_ENGINE_BACKEND", raising=False)
    monkeypatch.delenv("Q_ENGINE_PRECISION", raising=False)
    clear_registry_cache()
    yield
    clear_registry_cache()


def _dummy_factory(*_args: Any, **_kwargs: Any) -> Any:
    return object()


def _make_desc(
    name: str,
    *,
    engine_family: str = "rust",
    device_kind: str = "cpu",
    priority: int = 50,
    available: bool = True,
    unavailable_reason: str | None = None,
    precisions: frozenset[str] = frozenset({"double"}),
    default_precision: str = "double",
    **cap_flags: bool,
) -> BackendDescriptor:
    caps = Capabilities(
        name=name,
        engine_family=engine_family,  # type: ignore[arg-type]
        device_kind=device_kind,  # type: ignore[arg-type]
        available=available,
        unavailable_reason=unavailable_reason,
        precisions=precisions,  # type: ignore[arg-type]
        default_precision=default_precision,  # type: ignore[arg-type]
        **cap_flags,
    )
    return BackendDescriptor(
        capabilities=caps,
        engine_factory=_dummy_factory,
        worker_pool_factory=_dummy_factory,
        priority=priority,
    )


# ---- Capabilities invariants


def test_capabilities_invariants() -> None:
    with pytest.raises(ValueError, match="unavailable_reason"):
        Capabilities(
            name="broken",
            engine_family="qgpu",
            device_kind="cuda",
            available=False,
            unavailable_reason="",
        )

    with pytest.raises(ValueError, match="at least one precision"):
        Capabilities(
            name="empty-prec",
            engine_family="rust",
            device_kind="cpu",
            available=True,
            precisions=frozenset(),
            default_precision="double",
        )

    with pytest.raises(ValueError, match="default_precision"):
        Capabilities(
            name="mismatch",
            engine_family="rust",
            device_kind="cpu",
            available=True,
            precisions=frozenset({"double"}),
            default_precision="spfp",
        )


# ---- Registry & Selection Rules


def test_auto_selection_priority_and_ordering(monkeypatch: pytest.MonkeyPatch) -> None:
    # Isolate from real discovered entry points for deterministic mock registry tests
    monkeypatch.setattr("q_engine.registry._discover_backends", dict)

    register_backend(
        _make_desc("rust-cpu", priority=50, supports_fire=True, supports_periodic=True)
    )
    register_backend(
        _make_desc(
            "metal",
            device_kind="metal",
            priority=80,
            supports_fire=True,
            supports_periodic=False,
        )
    )
    register_backend(
        _make_desc(
            "cuda",
            engine_family="qgpu",
            device_kind="cuda",
            priority=100,
            precisions=frozenset({"double", "spfp"}),
            default_precision="spfp",
        )
    )
    register_backend(
        _make_desc(
            "hip",
            engine_family="qgpu",
            device_kind="hip",
            priority=90,
            available=False,
            unavailable_reason="no ROCm device",
        )
    )

    avail = available_backends()
    assert list(avail.keys()) == ["cuda", "metal", "rust-cpu"]

    all_caps = available_backends(include_unavailable=True)
    assert list(all_caps.keys()) == ["cuda", "hip", "metal", "rust-cpu"]
    assert all_caps["hip"].unavailable_reason == "no ROCm device"

    # Highest-priority available backend wins with its default precision
    desc, prec = resolve_backend_and_precision("auto", precision="auto")
    assert desc.name == "cuda"
    assert prec == "spfp"

    # Capability filtering picks highest-priority matching backend
    desc_fire, prec_fire = resolve_backend_and_precision(
        "auto", require={"supports_fire": True}
    )
    assert desc_fire.name == "metal"
    assert prec_fire == "double"

    desc_pbc, _ = resolve_backend_and_precision(
        "auto", require={"supports_periodic": True}
    )
    assert desc_pbc.name == "rust-cpu"


def test_precision_spfp_raises_on_f64_only_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("q_engine.registry._discover_backends", dict)
    register_backend(_make_desc("rust-cpu", priority=50, precisions=frozenset({"double"})))

    # Explicit backend + unsupported precision -> UnsupportedCapabilityError
    with pytest.raises(UnsupportedCapabilityError, match="spfp"):
        get_backend("rust-cpu", precision="spfp")

    # Auto backend + unsupported precision -> UnsupportedCapabilityError
    with pytest.raises(UnsupportedCapabilityError, match="spfp"):
        get_backend("auto", precision="spfp")

    # Invalid precision string -> InputError
    with pytest.raises(InputError, match="precision"):
        get_backend("rust-cpu", precision="fp16")


def test_unavailable_and_unknown_backend_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("q_engine.registry._discover_backends", dict)
    register_backend(
        _make_desc(
            "cuda",
            engine_family="qgpu",
            device_kind="cuda",
            available=False,
            unavailable_reason="missing libcudart.so.12",
        )
    )

    with pytest.raises(BackendUnavailableError, match="missing libcudart.so.12"):
        get_backend("cuda")

    with pytest.raises(BackendUnavailableError, match="not registered"):
        get_backend("nonexistent")

    with pytest.raises(BackendUnavailableError, match="missing libcudart.so.12"):
        get_backend("auto")


def test_env_overrides_for_auto(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("q_engine.registry._discover_backends", dict)
    register_backend(_make_desc("rust-cpu", priority=50))
    register_backend(
        _make_desc(
            "cuda",
            engine_family="qgpu",
            device_kind="cuda",
            priority=100,
            precisions=frozenset({"double", "spfp"}),
            default_precision="spfp",
        )
    )

    monkeypatch.setenv("Q_ENGINE_BACKEND", "rust-cpu")
    desc, prec = resolve_backend_and_precision("auto", precision="auto")
    assert desc.name == "rust-cpu"
    assert prec == "double"

    monkeypatch.setenv("Q_ENGINE_BACKEND", "cuda")
    monkeypatch.setenv("Q_ENGINE_PRECISION", "double")
    desc2, prec2 = resolve_backend_and_precision("auto", precision="auto")
    assert desc2.name == "cuda"
    assert prec2 == "double"


def test_fault_tolerant_entry_point_discovery(monkeypatch: pytest.MonkeyPatch) -> None:
    class _BrokenEP:
        name = "broken-cuda"

        def load(self) -> Any:
            raise OSError("libcudart.so.12: cannot open shared object file")

    monkeypatch.setattr("q_engine.registry.entry_points", lambda group: [_BrokenEP()])
    monkeypatch.setattr("q_engine.registry.find_spec", lambda name: None)
    clear_registry_cache()

    assert available_backends() == {}
    all_b = available_backends(include_unavailable=True)
    assert "broken-cuda" in all_b
    assert not all_b["broken-cuda"].available
    assert "libcudart.so.12" in (all_b["broken-cuda"].unavailable_reason or "")


# ---- Pure-Python Config parsing & requirements inference


def test_config_from_inp_and_requirements(tmp_path: Path) -> None:
    cfg = Config.from_inp(FIXTURES / "benzene.inp")
    assert cfg.steps == 20
    assert cfg.stepsize == 1.0
    assert cfg.temperature == 300.0
    assert cfg.lambdas == (0.5, 0.5)
    assert Path(cfg.topology).name == "benzene.top"
    assert cfg.infer_requirements() == {}

    # Minimize & NEQ & PBC detection
    min_inp = tmp_path / "min.inp"
    base_txt = (FIXTURES / "benzene.inp").read_text()
    min_inp.write_text(
        base_txt.replace("[MD]\n", "[MD]\nminimize                  on\n", 1)
        + "\n[lambda_scaling]\n0 1\n"
    )
    min_cfg = Config.from_inp(min_inp)
    assert min_cfg.is_minimizing
    assert min_cfg.has_neq
    reqs = min_cfg.infer_requirements()
    assert reqs.get("supports_fire") is True
    assert reqs.get("supports_neq") is True


def test_restraints_coercion() -> None:
    p = PosRestraint(1, 0, (1.0, 2.0, 3.0), (10.0, 10.0, 10.0))
    assert p.x == Coord(1.0, 2.0, 3.0)
    d = DistRestraint(1, 2, 1.5, 2.5, 10.0)
    assert d.ipsi == 0
    with pytest.raises(InputError):
        DistRestraint(0, 2, 1.5, 2.5, 10.0)


# ---- Mock-backed QgpuEngineAdapter normalization & edge-case tests


class _MockQgpuError(RuntimeError):
    pass


class _MockQgpuInputError(_MockQgpuError, ValueError):
    pass


class _MockQgpuConstraintError(_MockQgpuError):
    pass


class _MockQgpuCudaError(_MockQgpuError):
    pass


@dataclass(frozen=True, kw_only=True)
class _MockQgpuConfig:
    topology: str
    fep: str = ""
    restart: str = ""
    seed: int | None = 0
    initial_temperature: float | None = None
    shell_radius: float | None = 0.85
    exclude_bonded: bool | None = False
    solute_solute: float | None = 10.0
    solvent_solvent: float | None = 10.0
    solute_solvent: float | None = 10.0
    q_atom: float | None = 99.0
    lrf: bool | None = False
    lrf_cutoff: float | None = 99.0
    radial_force: float | None = -1.0
    polarisation: bool | None = True
    polarisation_force: float | None = -1.0
    charge_correction: bool | None = True
    non_bond: int | None = 30
    hmr: bool | None = False
    hmr_target_mass: float | None = 3.024
    solute_constraint_algorithm: str | None = "shake"
    solvent_constraint_algorithm: str | None = "shake"
    steps: int | None = 10
    stepsize: float | None = 1.0
    temperature: float | None = 300.0
    thermostat: str | None = "berendsen"
    bath_coupling: float | None = 100.0
    constrain_solvent: bool | None = False
    constrain_solute: bool | None = False
    constrain_hydrogens: bool | None = False
    separate_scaling: bool | None = False
    shell_force: float | None = 10.0
    lambdas: tuple[float, ...] = (0.5, 0.5)
    foreign_lambdas: tuple[float, ...] = ()
    rest_scale: float = 1.0
    foreign_rest: tuple[float, ...] = ()
    seq_restraints: tuple[Any, ...] = ()
    dist_restraints: tuple[Any, ...] = ()
    ang_restraints: tuple[Any, ...] = ()
    wall_restraints: tuple[Any, ...] = ()
    pos_restraints: tuple[Any, ...] = ()
    output: int | None = 5
    energy: int | None = 0
    trajectory: int | None = 0
    energy_file: str = ""
    trajectory_file: str = ""
    final_file: str = ""
    trajectory_atoms: str = ""

    def __post_init__(self) -> None:
        if (self.energy or 0) > 0 and not self.energy_file:
            raise _MockQgpuInputError("energy > 0 needs energy_file (or set energy=0)")


def _make_mock_qgpu_module(
    *,
    n_atoms: int = 4,
    n_shells: int = 0,
    with_load_restart: bool = False,
) -> Any:
    class _MockNativeHandle:
        def __init__(self, n_states: int) -> None:
            self.n_states = n_states

    class _MockEngine:
        def __init__(self, cfg: _MockQgpuConfig, device: int = 0, precision: str = "double"):
            self.config = cfg
            self.device = device
            self.precision = precision
            self.n_atoms = n_atoms
            self._native = _MockNativeHandle(len(cfg.lambdas))
            self.broken = False
            self.seen_energy_files: list[str] = []
            self._coords = np.arange(n_atoms * 3, dtype=np.float64).reshape(n_atoms, 3)
            self._vels = np.ones((n_atoms, 3), dtype=np.float64) * 0.25
            self._theta = np.zeros(n_shells, dtype=np.float64)

        def update_config(self, **changes: Any) -> None:
            if "foreign_lambdas" in changes:
                changes.setdefault("foreign_rest", ())
            self.config = dc_replace(self.config, **changes)

        def run(self) -> Any:
            if self.broken:
                raise _MockQgpuError("engine is in broken state")
            self.seen_energy_files.append(self.config.energy_file)
            if self.config.energy_file:
                Path(self.config.energy_file).write_bytes(b"MOCK_Q_EN_BYTES")
            n_frames = (
                int(self.config.steps // self.config.energy)
                if (self.config.energy or 0) > 0
                else 0
            )
            n_states = len(self.config.lambdas)
            n_targets = len(self.config.foreign_lambdas)
            # Deliberately return int32 steps and 0-width foreign arrays (exact bindings.cpp behavior)
            steps = (
                np.arange(1, n_frames + 1, dtype=np.int32) * int(self.config.energy or 1)
                if n_frames
                else np.empty(0, dtype=np.int32)
            )
            return SimpleNamespace(
                lambdas=np.asarray(self.config.lambdas, dtype=np.float64),
                steps=steps,
                q_energy=np.zeros((n_frames, n_states), dtype=np.float64),
                upot=np.full(n_frames, -12.5, dtype=np.float64),
                ukin=np.full(n_frames, 3.5, dtype=np.float64),
                utot=np.full(n_frames, -9.0, dtype=np.float64),
                final_q=np.zeros(n_states, dtype=np.float64),
                final_upot=-12.5,
                final_ukin=3.5,
                final_utot=-9.0,
                foreign_lambdas=np.asarray(self.config.foreign_lambdas, dtype=np.float64),
                foreign_work=np.zeros((n_frames, n_targets), dtype=np.float64),
                final_foreign_work=np.zeros(n_targets, dtype=np.float64),
            )

        def get_state(self) -> dict[str, np.ndarray]:
            if self.broken:
                raise _MockQgpuError("cannot get_state while broken")
            # QGPU returns no "box" key
            return {
                "coords": self._coords.copy(),
                "velocities": self._vels.copy(),
                "theta_corr": self._theta.copy(),
            }

        def set_state(self, state: dict[str, Any]) -> None:
            # Native QGPU requires all 3 keys and clears broken_
            self._coords = np.asarray(state["coords"], dtype=np.float64).copy()
            self._vels = np.asarray(state["velocities"], dtype=np.float64).copy()
            self._theta = np.asarray(state["theta_corr"], dtype=np.float64).copy()
            self.broken = False

    if with_load_restart:
        def _load_restart(self: Any, path: str) -> None:
            parsed = read_q_restart(Path(path).read_bytes(), self.n_atoms, n_shells=n_shells)
            self.set_state(parsed)

        _MockEngine.load_restart = _load_restart  # type: ignore[attr-defined]

    return SimpleNamespace(
        Config=_MockQgpuConfig,
        Engine=_MockEngine,
        InputError=_MockQgpuInputError,
        ConstraintError=_MockQgpuConstraintError,
        CudaError=_MockQgpuCudaError,
        QgpuError=_MockQgpuError,
        Coord=Coord,
        SeqRestraint=q_engine.SeqRestraint,
        PosRestraint=PosRestraint,
        DistRestraint=DistRestraint,
        AngRestraint=q_engine.AngRestraint,
        WallRestraint=q_engine.WallRestraint,
    )


def test_qgpu_adapter_normalization_and_scratch_energy(tmp_path: Path) -> None:
    mock_mod = _make_mock_qgpu_module(n_atoms=4, n_shells=0)
    caps = Capabilities(
        name="cuda",
        engine_family="qgpu",
        device_kind="cuda",
        available=True,
        precisions=frozenset({"double", "spfp"}),
        default_precision="spfp",
        supports_hmr=True,
        supports_rest2=True,
        supports_foreign_work=True,
    )
    cfg = Config(
        topology=str(FIXTURES / "benzene.top"),
        fep=str(FIXTURES / "benzene.fep"),
        steps=10,
        stepsize=1.0,
        temperature=300.0,
        initial_temperature=300.0,
        seed=1,
        energy=5,
        energy_file="",  # Allowed in q_engine.Config; QGPU adapter stages a temp file!
        lambdas=(0.5, 0.5),
    )

    with QgpuEngineAdapter(cfg, capabilities=caps, precision="spfp", _qgpu_mod=mock_mod) as eng:
        assert eng.backend == "cuda"
        assert eng.precision == "spfp"
        assert eng.n_atoms == 4
        assert eng.n_states == 2
        assert eng.runs == 0
        # User-visible config keeps energy_file == "" (hiding internal scratch path)
        assert eng.config.energy_file == ""

        # State invariants: 1D (0,) float64 theta_corr and box=None
        st = eng.get_state()
        assert st["box"] is None
        assert st["theta_corr"].dtype == np.float64
        assert st["theta_corr"].shape == (0,)

        # Run with steps override + verify int32->int64, 0-width foreign_*->None, scratch cleanup
        res = eng.run(steps=15)
        assert isinstance(res, RunResult)
        assert eng.runs == 1
        assert res.steps.dtype == np.int64
        assert res.steps.tolist() == [5, 10, 15]
        assert res.foreign_lambdas is None
        assert res.foreign_work is None
        assert res.final_foreign_work is None
        assert res.foreign_rest is None
        assert res.energy_file_bytes() == b"MOCK_Q_EN_BYTES"

        # Verify scratch file was staged and cleaned up after run()
        staged_used = eng._eng.seen_energy_files[-1]
        assert staged_used != ""
        assert not Path(staged_used).exists()

        # CSV export fallback on QGPU RunResult
        csv_path = tmp_path / "energies.csv"
        res.append_csv(csv_path, run="w0")
        assert len(res.to_records("w0")) == 3
        with pytest.raises(InputError):
            res.append_csv(csv_path, run="w0", if_exists="error")
        res.append_csv(csv_path, run="w0", if_exists="continue")
        res.append_csv(csv_path, run="w0", if_exists="replace")

        # Foreign lambdas enabled -> non-None float64 arrays
        eng.update_config(foreign_lambdas=(0.25, 0.75))
        res_fw = eng.run(steps=10)
        assert res_fw.foreign_lambdas is not None
        assert res_fw.foreign_lambdas.tolist() == [0.25, 0.75]
        assert res_fw.foreign_work is not None
        assert res_fw.foreign_work.shape == (2, 2)
        assert res_fw.final_foreign_work is not None
        assert res_fw.final_foreign_work.shape == (2,)
        assert res_fw.foreign_rest is not None
        assert res_fw.foreign_rest.tolist() == [1.0, 1.0]

        # Partial set_state, NaN validation, box rejection, and broken_ recovery
        new_coords = st["coords"] + 1.0
        eng.set_state({"coords": new_coords})
        assert np.allclose(eng.get_state()["coords"], new_coords)
        assert np.allclose(eng.coordinates([0, 2]), new_coords[[0, 2]].astype(np.float32))
        assert eng.coordinates().dtype == np.float32

        bad_coords = new_coords.copy()
        bad_coords[0, 0] = np.nan
        with pytest.raises(InputError, match="finite"):
            eng.set_state({"coords": bad_coords})

        with pytest.raises(UnsupportedCapabilityError, match="periodic"):
            eng.set_state({"box": (np.ones(3), np.zeros(3))})

        # Simulate broken_ = True and verify full-state set_state recovers cleanly
        eng._eng.broken = True
        with pytest.raises(QEngineError):
            eng.run()
        eng.set_state(
            {
                "coords": new_coords,
                "velocities": st["velocities"],
                "theta_corr": np.empty(0, dtype=np.float64),
            }
        )
        assert eng.run().n_frames == 2

        # Unsupported capabilities on QGPU
        with pytest.raises(UnsupportedCapabilityError):
            eng.compute()
        with pytest.raises(UnsupportedCapabilityError):
            eng.copy()
        with pytest.raises(UnsupportedCapabilityError, match="fixed fields"):
            eng.update_config(seed=99)
        with pytest.raises(UnsupportedCapabilityError, match="langevin"):
            eng.update_config(thermostat="langevin")

        # Pure-Python Q Fortran restart write/load fallback round-trip
        rst_path = tmp_path / "saved.re"
        eng.write_restart(rst_path)
        assert rst_path.is_file()
        eng.set_state({"coords": np.zeros((4, 3))})
        eng.load_restart(rst_path)
        assert np.allclose(eng.get_state()["coords"], new_coords)


def test_q_restart_binary_roundtrip_with_shells() -> None:
    orig = {
        "coords": np.linspace(0.0, 11.0, 12, dtype=np.float64).reshape(4, 3),
        "velocities": np.linspace(-1.0, 1.0, 12, dtype=np.float64).reshape(4, 3),
        "theta_corr": np.array([0.125, -0.25, 0.5], dtype=np.float64),
    }
    raw = write_q_restart(orig)
    parsed = read_q_restart(raw, n_atoms=4, n_shells=3)
    assert np.array_equal(parsed["coords"], orig["coords"])
    assert np.array_equal(parsed["velocities"], orig["velocities"])
    assert parsed["theta_corr"].dtype == np.float64
    assert np.allclose(parsed["theta_corr"], orig["theta_corr"], atol=1e-6)
    assert parsed["box"] is None


def test_qgpu_error_translation() -> None:
    mock_mod = _make_mock_qgpu_module(n_atoms=2, n_shells=0)
    caps = Capabilities(
        name="cuda",
        engine_family="qgpu",
        device_kind="cuda",
        available=True,
        precisions=frozenset({"double"}),
        default_precision="double",
    )
    cfg = Config(
        topology=str(FIXTURES / "benzene.top"),
        fep=str(FIXTURES / "benzene.fep"),
        steps=5,
        stepsize=1.0,
        temperature=300.0,
        initial_temperature=300.0,
        seed=1,
        lambdas=(0.5, 0.5),
    )
    with QgpuEngineAdapter(cfg, capabilities=caps, precision="double", _qgpu_mod=mock_mod) as eng:
        def _boom_cuda() -> Any:
            raise _MockQgpuCudaError("out of memory")

        def _boom_shake() -> Any:
            raise _MockQgpuConstraintError("SHAKE failed")

        eng._eng.run = _boom_cuda
        with pytest.raises(DeviceError, match="out of memory"):
            eng.run()

        eng._eng.run = _boom_shake
        with pytest.raises(ConstraintError, match="SHAKE failed"):
            eng.run()


def test_rust_metal_latch_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    from q_engine.backends import rust as rust_backend

    fake_rf = SimpleNamespace(_native=SimpleNamespace())
    monkeypatch.setattr(rust_backend, "_METAL_LATCHED", None)
    monkeypatch.delenv("RUSTFEP_METAL", raising=False)

    rust_backend._ensure_metal_mode(fake_rf, False, "rust-cpu")
    assert rust_backend.os.environ["RUSTFEP_METAL"] == "0"
    rust_backend._mark_metal_latched(False)

    # Same mode succeeds; switching to metal raises BackendUnavailableError
    rust_backend._ensure_metal_mode(fake_rf, False, "rust-cpu")
    with pytest.raises(BackendUnavailableError, match="latched"):
        rust_backend._ensure_metal_mode(fake_rf, True, "metal")


def test_qgpu_get_backends_without_native_so(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    from q_engine.backends import qgpu as qgpu_backend

    fake_native = types.ModuleType("qgpu._native")
    fake_native.is_available = lambda _prec: False  # type: ignore[attr-defined]
    fake_qgpu = types.ModuleType("qgpu")
    fake_qgpu._native = fake_native  # type: ignore[attr-defined]
    fake_qgpu.Config = _MockQgpuConfig  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "qgpu", fake_qgpu)
    monkeypatch.setitem(sys.modules, "qgpu._native", fake_native)

    descs = qgpu_backend.get_backends()
    assert len(descs) == 1
    assert descs[0].name == "cuda"
    assert descs[0].available is False
    assert "not built or installed" in (descs[0].capabilities.unavailable_reason or "")

