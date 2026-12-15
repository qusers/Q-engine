# Unified Engine Protocol (`q_engine`)

This specification defines the engine-agnostic Python contract for `qusers/Q-engine`:
how the pure-Python `q-engine` frontend (MIT-licensed, `python/`) discovers, selects,
configures, drives, and parallelizes native molecular dynamics backends
(`LGPL-2.1-or-later`, under `engines/rust/` and `engines/qgpu/`).

It serves as both the canonical protocol specification (`specifications/engine-protocol.md`)
and the exact implementation blueprint for backend adapters and workflows.

---

## 1. Distribution & Entry-Point Discovery Architecture

### 1.1 Package & Licensing Split

| PyPI Distribution | Python Import | Source Tree | License | Role |
|---|---|---|---|---|
| `q-engine` | `q_engine` | `python/` | `MIT` | Pure-Python frontend: protocols, registry, unified `Config`/`Engine`/`RunResult`, adapters, workflows, analysis re-exports. Depends on `numpy>=1.24` (and `q-engine-rust` as default runtime backend once published). |
| `q-engine-rust` | `rustfep` | `engines/rust/crates/rustfep-py/` | `LGPL-2.1-or-later` | PyO3 (`abi3-py310`, maturin) Rust CPU + optional macOS Metal backend, plus `qfep` and `foreign_bar` analysis. |
| `q-engine-cuda12` | `qgpu` | `engines/qgpu/python/` | `LGPL-2.1-or-later` | pybind11 C++17/CUDA backend (`qgpu._core` double, `qgpu._core_spfp` SPFP). |
| `q-engine-rocm` | `qgpu` | `engines/qgpu/python/` | `LGPL-2.1-or-later` | pybind11 C++17/HIP backend for AMD GPUs. |

Because `q-engine` communicates with native backends strictly through Python entry-point
discovery and public module interfaces, workflows and user code depend only on the MIT
frontend while dynamically binding to whichever LGPL-2.1-or-later native engine packages
are installed in the environment.

### 1.2 Entry-Point Group Contract

Native backend distributions register plugin factories under the standard Python
entry-point group **`q_engine.backends`**:

```toml
# engines/rust/crates/rustfep-py/pyproject.toml
[project.entry-points."q_engine.backends"]
rust = "rustfep._q_engine_backend:get_backends"
```

```toml
# engines/qgpu/python/pyproject.toml
[project.entry-points."q_engine.backends"]
qgpu = "qgpu._q_engine_backend:get_backends"
```

Each entry-point target MUST be a zero-argument callable:

```python
def get_backends() -> Sequence[BackendDescriptor] | Mapping[str, BackendDescriptor]:
    ...
```

A single distribution MAY return multiple `BackendDescriptor` entries (for example,
`q-engine-rust` registers both `"rust-cpu"` and `"metal"`; `q-engine-cuda12` registers
`"cuda"` and optionally `"qgpu-cpu"` when a C++ CPU binding is present).

### 1.3 `BackendDescriptor` and Registry API (`q_engine.registry`)

```python
@dataclass(frozen=True)
class BackendDescriptor:
    capabilities: Capabilities
    engine_factory: Callable[..., EngineBackend]
    worker_pool_factory: Callable[..., WorkerPool]
    priority: int = 50
    parse_inp: Callable[[str], dict[str, Any]] | None = None
    resolve_config: Callable[..., dict[str, Any]] | None = None

    @property
    def name(self) -> str:
        return self.capabilities.name

    @property
    def available(self) -> bool:
        return self.capabilities.available
```

**Canonical Backend Names & Default Priorities:**

| Backend Name | `engine_family` | `device_kind` | Default `priority` | Registered By |
|---|---|---|---|---|
| `"cuda"` | `"qgpu"` | `"cuda"` | `100` | `q-engine-cuda12` (`qgpu`) |
| `"hip"` | `"qgpu"` | `"hip"` | `90` | `q-engine-rocm` (`qgpu`) |
| `"metal"` | `"rust"` | `"metal"` | `80` | `q-engine-rust` (`rustfep`, macOS `--features metal`) |
| `"rust-cpu"` | `"rust"` | `"cpu"` | `50` | `q-engine-rust` (`rustfep`, always registered) |
| `"qgpu-cpu"` | `"qgpu"` | `"cpu"` | `10` | Reserved for future QGPU C++ CPU binding |

**Discovery & Registry Functions (`q_engine.registry`, re-exported in `q_engine`):**

- `available_backends(*, include_unavailable: bool = False) -> dict[str, Capabilities]`
  - Discovers all entry points in `importlib.metadata.entry_points(group="q_engine.backends")`
    (plus any built-in fallback adapters if a native package is importable in an editable/dev
    layout without installed entry-point metadata, e.g. `rustfep` or `qgpu` already on `sys.path`).
  - Returns a `dict` mapping backend name to `Capabilities`, ordered by descending `priority`,
    then ascending `name`.
  - When `include_unavailable=False` (default), returns only backends with `available=True`.
  - **Fault tolerance:** If loading an entry point raises `ImportError`, `OSError` (e.g.,
    missing `libcudart.so`), or `RuntimeError`, discovery MUST NOT crash `import q_engine`.
    Instead, it records an unavailable `Capabilities` entry (visible with
    `include_unavailable=True`) with `unavailable_reason=f"{type(exc).__name__}: {exc}"`.
- `get_backend(name: str = "auto", *, precision: str = "auto", require: Mapping[str, object] | None = None) -> BackendDescriptor`
  - Resolves and returns the selected `BackendDescriptor` according to Section 2.
- `register_backend(descriptor: BackendDescriptor, *, replace: bool = False) -> None`
  - Programmatic registration (primarily for tests and custom third-party backends).
- `clear_registry_cache() -> None`
  - Resets cached entry-point discovery (for tests).

---

## 2. `Capabilities`, Backend Selection, and Precision Rules

### 2.1 `Capabilities` Dataclass (`q_engine.protocol`)

```python
DeviceKind = Literal["cpu", "metal", "cuda", "hip"]
EngineFamily = Literal["rust", "qgpu"]
Precision = Literal["double", "spfp"]

@dataclass(frozen=True)
class Capabilities:
    name: str
    engine_family: EngineFamily
    device_kind: DeviceKind
    available: bool
    unavailable_reason: str | None = None
    precisions: frozenset[Precision] = frozenset({"double"})
    default_precision: Precision = "double"
    supports_fire: bool = False
    supports_hmr: bool = False
    supports_rest2: bool = False
    supports_foreign_work: bool = False
    supports_neq: bool = False
    # Extended introspection flags (all default False for forward compatibility)
    supports_periodic: bool = False
    supports_langevin: bool = False
    supports_compute: bool = False
    supports_in_memory_energy: bool = False
    supports_in_process_copy: bool = False
```

**Invariants:**
- If `available is False`, `unavailable_reason` MUST be a non-empty string explaining why
  (e.g., `"built without cargo feature 'metal'"`, `"no visible CUDA devices"`,
  `"missing libcudart.so.12"`).
- If `available is True`, `precisions` MUST be non-empty and `default_precision in precisions`.

### 2.2 Baseline Capability Matrix (Verified Against Current Sources)

| Capability | `rust-cpu` | `metal` | `cuda` (`feature/qgpu`) | `cuda` (`+qgpu_fep_workflow`) | `hip` | `qgpu-cpu` (reserved) |
|---|---|---|---|---|---|---|
| `engine_family` | `"rust"` | `"rust"` | `"qgpu"` | `"qgpu"` | `"qgpu"` | `"qgpu"` |
| `device_kind` | `"cpu"` | `"metal"` | `"cuda"` | `"cuda"` | `"hip"` | `"cpu"` |
| `precisions` | `{"double"}` | `{"double"}` | installed subset of `{"double", "spfp"}` | installed subset of `{"double", "spfp"}` | installed subset of `{"double", "spfp"}` | `{"double"}` |
| `default_precision` | `"double"` | `"double"` | `"spfp"` if installed else `"double"` | `"spfp"` if installed else `"double"` | `"spfp"` if installed else `"double"` | `"double"` |
| `supports_fire` | `True` | `True` | `False` | `False` | `False` | `False` |
| `supports_hmr` | `True` | `True` | `True` | `True` | `True` | `True` |
| `supports_rest2` | `True` | `True` | `True` | `True` | `True` | `True` |
| `supports_foreign_work` | `True` | `True` | `True` | `True` | `True` | `True` |
| `supports_neq` | `True` | `True` | `False` | `False` | `False` | `False` |
| `supports_periodic` | `True` | `False`* | `False` | `False` | `False` | `False` |
| `supports_langevin` | `False`† | `False`† | `False` | `True`‡ | `False` | `False` |
| `supports_compute` | `True` | `True` | `False` | `False` | `False` | `False` |
| `supports_in_memory_energy` | `True` | `True` | `False`§ | `False`§ | `False`§ | `False`§ |
| `supports_in_process_copy` | `True` | `True` | `False` | `False` | `False` | `False` |

Notes on the matrix:
- **`*` (`metal` periodic):** `rustfep`'s Metal path offloads sphere pair kernels (`pp`, `pw`, `ww`)
  using f32 + compensated accumulation while Q/bonded/integration stay in f64 on CPU; periodic
  boxes run CPU kernels automatically. Thus `metal` advertises `supports_periodic=False` so
  `backend="auto"` does not claim GPU acceleration on periodic runs.
- **`†` (`rust` Langevin):** `rustfep` parses `langevin_friction` and `langevin_seed` for config
  parity, but `thermostat = "langevin"` currently raises `InputError` on `main` (tracked in
  PR #40). The `rust` entry point MUST probe or flip `supports_langevin=True` only once
  `thermostat="langevin"` is enabled in `rustfep`.
- **`‡` (`qgpu` Langevin):** `qgpu`'s entry point MUST dynamically detect Langevin support
  (e.g., `"langevin_friction" in Config.__dataclass_fields__`) so it reports `False` on
  `feature/qgpu` and `True` automatically once `feature/qgpu_fep_workflow` is merged.
- **`§` (`qgpu` in-memory energy):** Native `qgpu` requires a non-empty `energy_file` whenever
  `energy > 0`. The `q_engine` QGPU adapter MAY transparently stage a temporary scratch file when
  a workflow requests `energy > 0, energy_file=""` (see Section 4.4), while `Capabilities.supports_in_memory_energy`
  truthfully reflects native zero-I/O capability.

### 2.3 Selection Rules for `backend="auto"` and `precision="auto"`

1. **Precision validation (first):**
   - Valid `precision` arguments are `"auto"`, `"double"`, and `"spfp"`.
   - Any other value MUST raise `InputError`.
2. **Environment override:**
   - If `backend == "auto"` and `os.environ.get("Q_ENGINE_BACKEND")` is non-empty, treat it as
     an explicit request for `backend = os.environ["Q_ENGINE_BACKEND"].strip()`.
   - Likewise, if `precision == "auto"` and `os.environ.get("Q_ENGINE_PRECISION")` is non-empty,
     treat it as an explicit request for `precision = os.environ["Q_ENGINE_PRECISION"].strip()`.
3. **Explicit `backend="<name>"`:**
   - Look up `<name>` in the registry (including unavailable descriptors).
   - If not registered at all → raise `BackendUnavailableError` listing all registered names.
   - If registered with `available=False` → raise `BackendUnavailableError` including
     `caps.unavailable_reason`.
   - Check precision:
     - If `precision == "auto"` → resolved precision is `caps.default_precision`.
     - If `precision != "auto"` and `precision not in caps.precisions` → MUST raise
       **`UnsupportedCapabilityError`** (e.g., `Engine(cfg, backend="rust-cpu", precision="spfp")`
       raises `UnsupportedCapabilityError("Backend 'rust-cpu' supports precisions {'double'}, not 'spfp'; pass precision='auto' or precision='double'")`).
     - **NEVER silently ignore an explicit `precision` request.**
   - Check any required capabilities (e.g., `supports_neq` if `[lambda_scaling]` is present,
     `supports_fire` if `[MD] minimize on` is present, `supports_langevin` if
     `thermostat == "langevin"`): if unsatisfied → raise `UnsupportedCapabilityError`.
4. **Automatic `backend="auto"`:**
   - Start with all registered descriptors where `available is True`, ordered by descending
     `priority` (`cuda > hip > metal > rust-cpu > qgpu-cpu`).
   - If zero backends are available → raise `BackendUnavailableError` summarizing why installed
     backends are unavailable.
   - Filter by explicit `precision` (if `precision != "auto"`): keep only backends where
     `precision in caps.precisions`. If none match → raise `UnsupportedCapabilityError` listing
     available backends and their supported precisions.
   - Filter by any inferred/explicit `require` capabilities (e.g., `supports_periodic`,
     `supports_fire`, `supports_neq`, `supports_langevin`). If none match → raise
     `UnsupportedCapabilityError` naming the missing capability.
   - Select the highest-priority remaining descriptor, and if `precision == "auto"`, resolve
     precision to `descriptor.capabilities.default_precision`.

### 2.4 Process-Wide Metal Latch Caveat in `engines/rust`

In the current `engines/rust/crates/rustfep/src/par.rs`, `par::metal()` caches the
`RUSTFEP_METAL` environment variable in a process-wide `OnceLock<bool>` on the first
force/MD evaluation. Until `NativeEngine` gains a per-instance `use_metal: bool` flag:
- Selecting `backend="metal"` sets `os.environ["RUSTFEP_METAL"] = "1"` before the first run;
  selecting `backend="rust-cpu"` sets `os.environ["RUSTFEP_METAL"] = "0"` before the first run.
- Once any `rust` engine in the process has executed `run()` or `compute()`, switching between
  `"rust-cpu"` and `"metal"` within the same Python process MUST raise `BackendUnavailableError`
  with a clear message (rather than silently running on the wrong device!).
- Exposing `rustfep._native.metal_if_started() -> bool | None` (analogous to `threads_if_started()`
  and `fast_if_started()`) or a per-engine flag is the recommended follow-up in `engines/rust`.

---

## 3. Core API Contract: `Engine`, `Config`, `State`, `RunResult`, and Errors

### 3.1 Typed Exception Hierarchy (`q_engine.errors`)

```text
RuntimeError
 └── QEngineError                   # Base class for all Q-engine errors
      ├── InputError(QEngineError, ValueError)
      │                             # Invalid files, .inp syntax, config values, state shapes/NaNs
      ├── ConstraintError           # SHAKE / LINCS / SETTLE / FIRE constraint convergence failure
      ├── BackendUnavailableError   # Requested backend not installed, no GPU, or runtime unavailable
      ├── UnsupportedCapabilityError# Backend is available, but lacks requested precision or feature
      ├── DeviceError               # Native GPU/device runtime error (CUDA / HIP / Metal failure)
      ├── WorkerDiedError           # Worker subprocess crashed or closed IPC pipe unexpectedly
      └── QfepError                 # qfep analysis failure (carries `.output: str` partial report)
```

Compatibility notes:
- `InputError` MUST subclass both `QEngineError` and `ValueError`, matching `rustfep.InputError`
  so callers catching `ValueError` or `QEngineError` both work.
- Adapters MUST translate native exceptions (`rustfep.errors.*`, `qgpu.errors.*`, `ValueError`,
  `RuntimeError`) into the corresponding `q_engine.errors.*` subclass, chaining with `from exc`.
- `qgpu.errors.CudaError` maps to `q_engine.errors.DeviceError`.

### 3.2 `State` Contract (`q_engine.protocol.State`)

```python
class State(TypedDict):
    coords: np.ndarray                         # (n_atoms, 3), float64, Å
    velocities: np.ndarray                     # (n_atoms, 3), float64, Å / Q_time_unit
    box: tuple[np.ndarray, np.ndarray] | None  # None (sphere), or (lengths (3,), centre (3,)) float64
    theta_corr: np.ndarray                     # (n_shells,), float64 — ALWAYS 1D ndarray, NEVER None!
```

**Strict `State` Invariants across all backends:**
1. **`theta_corr` is ALWAYS a 1D `np.float64` `ndarray` of shape `(n_shells,)` — NEVER `None`.**
   - When a system has 0 water-polarization shells (`n_shells == 0`), `get_state()["theta_corr"]`
     MUST return `np.empty(0, dtype=np.float64)` (shape `(0,)`).
   - Note: Each shell carries a single scalar polarization angle correction (not a 3-vector),
     matching both `engines/qgpu/python/bindings.cpp` (`py::array_t<double>(s.theta_corr.size(), ...)`)
     and `engines/rust/crates/rustfep-py/src/lib.rs` (`Option<Vec<f32>>` of length `nshells`).
   - On `set_state()`, adapters MUST accept either a 1D `ndarray`/sequence of length `n_shells`
     (including empty `(0,)` for 0-shell systems) OR `None` (treated as empty `(0,)` on 0-shell
     systems; rejected with `InputError` if `n_shells > 0`).
   - **Float32 precision edge case in `rust`:** `rustfep`'s `NativeEngine::set_state` enforces
     that `theta_corr` elements round-trip cleanly through `f32` (`f64::from(v as f32) == v`),
     because Q's restart format stores `theta_corr` as 32-bit `REAL`. When transferring a `State`
     generated by `qgpu` (which computes `theta_corr` in `double`) into a `rust` engine, callers
     (or cross-backend transfer helpers) should be aware that non-f32-exact values raise
     `InputError` on `rust` unless quantized to `float32` first (`np.float32(t).astype(np.float64)`).
2. **`box` is ALWAYS present in `get_state()`:**
   - Returns `None` for spherical boundary systems (both `rust` and `qgpu`).
   - Returns `(lengths, centre)` where each is a shape `(3,)` `np.float64` `ndarray` for periodic
     systems (`rust` only).
   - On `qgpu`, `get_state()` injects `"box": None`; `set_state({"box": non_none})` raises
     `UnsupportedCapabilityError`.
3. **Copies & Partial Updates:**
   - `get_state()` always returns fresh copies (mutating returned arrays MUST NOT mutate engine
     internal state).
   - `set_state(state)` accepts a partial mapping containing any non-empty subset of
     `{"coords", "velocities", "box", "theta_corr"}`; omitted keys retain their current values.
     Unknown keys raise `InputError`. Non-finite values (`NaN`/`Inf`) or wrong shapes raise
     `InputError` without modifying engine state.
   - Because `qgpu`'s native `set_state(coords, velocities, theta_corr)` requires all three arrays,
     the `qgpu` adapter merges partial updates with `self.get_state()` before calling native
     `set_state`, and validates finiteness in Python (since `bindings.cpp` does not check `isfinite`).

### 3.3 Fresh-Start Maxwell Velocity Initialization Semantics

**Unified Contract:**
- When an `Engine` is constructed with a fresh start (`initial_temperature is not None` and
  `not restart` and NOT energy minimization `[MD] minimize on`), **Maxwell velocities MUST be
  drawn during `Engine.__init__()`** so that:
  1. `engine.get_state()["velocities"]` immediately contains the drawn velocities before the first
     `run()` call (matching `qgpu`'s `Handler::start_fresh` behavior).
  2. `engine.runs == 0`, `engine.last_result is None`, `engine.log == ""`.
  3. Zero output files (`energy_file`, `trajectory_file`, `final_file`, `log`) are written during
     `__init__`.
- **Implementation for `rust` adapter:** Perform the 0-step initialization handshake used in
  `rustfep.qgpu_compat.Engine.__init__` (temporarily clearing `steps=0`, intervals, and output
  paths, running 0 steps to draw velocities into `self._native`'s state, resetting `_runs=0` /
  `last_result=None` / `_last_log=""`, and restoring the caller's config). Skip this handshake
  when `[MD] minimize on` is active.
- **Implementation for `qgpu` adapter:** Already performed natively by `self._native.configure(...)`
  inside `qgpu.Engine.__init__`.
- **Cancelling or re-drawing velocities:**
  - Calling `set_state({"velocities": ...})` or `load_restart(path)` uses the supplied velocities
    and never redraws Maxwell velocities.
  - Re-drawing velocities mid-session via `update_config(seed=..., initial_temperature=...)` is
    supported on `rust` (`supports_reinit_velocities`) and raises `UnsupportedCapabilityError` on
    `qgpu` (where `seed` and `initial_temperature` are in `FIXED`).

### 3.4 Long File Paths (>80 Characters) Handling

Q's Fortran `prmfile` format (and `rustfep`'s `.inp` parser) limits `[files]` tokens to
`MAX_INP_PATH_LEN = 80` characters. `q_engine` adapters MUST hide this limit from users:

| Path Type | `qgpu` Adapter | `rust` Adapter |
|---|---|---|
| `final_file` (>80 chars after relpath) | Native `std::string` (no limit) | Pass `final_file=""` to `rustfep`; after `run()` succeeds, write `engine.restart_bytes()` directly to the full `Path` (`parent.mkdir(parents=True, exist_ok=True)`). |
| `energy_file` (>80 chars after relpath) | Native `std::string` (no limit) | Pass `energy_file=""` to `rustfep`; after `run()` succeeds, if `not res.has_rest and res.foreign_lambdas is None and res.energy_file_bytes()`, write via `res.write_energy_file(full_path)` (preserving table-only rules and REST2 warning). |
| `trajectory_file` (>80 chars after relpath) | Native `std::string` (no limit) | Stage a short unique temp filename inside `workdir` (e.g. `.qeng_trj_<hex>.dcd`, <= 24 chars), run, then `os.replace()` / `shutil.move()` to the target path (cleaning up on error). |
| `topology`, `fep`, `restart` (>80 chars after relpath) | Native `std::string` (no limit) | First compute shortest relative path against `workdir`; if still >80 chars, create a short temporary directory (under `/tmp` or `tempfile.mkdtemp(prefix="qe_")`) containing short symlinks (`top.top`, `fep.fep`, `rst.re`) for the duration of `Engine.__init__` / `load_restart`, cleaning up on `close()` (or immediately after load since `rustfep` reads topology/FEP/restart once at init!). |

**Important subtle edge case in `qgpu`:** `bindings.cpp::abs_inp()` rejects `read_inp(path)` if
`path.extension() != ".inp"`. If a caller passes a temporary input file without a `.inp` suffix
to `Config.from_inp()`, the `qgpu` adapter must either validate or stage a `.inp` copy (while
preferring `rustfep`'s parser when available or pure-Python `.inp` parsing).

### 3.5 `Config` and Restraints (`q_engine.config`, `q_engine.restraints`)

`q_engine.Config` is a frozen, keyword-only dataclass (`@dataclass(frozen=True, kw_only=True)`)
owned by the MIT `python/` package so user code and workflows never import `rustfep.Config` or
`qgpu.Config` directly.

- Restraint dataclasses (`Coord`, `SeqRestraint`, `PosRestraint`, `DistRestraint`,
  `AngRestraint`, `WallRestraint`) live in `q_engine.restraints` (1-based atom indices, identical
  field names and defaults to both engines). Each adapter converts them to `rustfep.*` or `qgpu.*`
  restraints internally.
- `Config.from_inp(path, **overrides)` parses any Q `.inp` file (resolving relative `[files]`
  paths against `Path(path).parent`) using a pure-Python / backend-delegated parser without
  requiring a specific native backend to be constructed first.
- `Config` carries optional `minimize` / FIRE fields or preserves extra `.inp` sections
  (`_base_text`, `_workdir`) so `Config.from_inp("min.inp")` round-trips `[MD] minimize on`
  and `[lambda_scaling]` cleanly on backends that support them.
- Unlike `qgpu.Config`, `q_engine.Config` **allows `energy > 0` with `energy_file=""`**
  (in-memory energy collection). When passed to the `qgpu` adapter, the adapter transparently
  provides a scratch `.en` path if `energy > 0 and not energy_file` and unlinks it after `run()`.
- Complete field inventory and cross-engine mapping are given in Section 5.2.

### 3.6 `Engine` Interface (`q_engine.protocol.EngineBackend` & `q_engine.Engine`)

```python
class Engine:
    def __init__(
        self,
        inp: Config | str | os.PathLike[str],
        *,
        backend: str = "auto",
        precision: str = "auto",
        device: int = 0,
        workdir: str | os.PathLike[str] | None = None,
        log: str | os.PathLike[str] | None = None,
    ) -> None: ...

    @classmethod
    def from_inp(
        cls,
        path: str | os.PathLike[str],
        *,
        backend: str = "auto",
        precision: str = "auto",
        device: int = 0,
        workdir: str | os.PathLike[str] | None = None,
        log: str | os.PathLike[str] | None = None,
    ) -> Engine: ...

    # ---- Lifecycle
    def close(self) -> None: ...              # Idempotent; subsequent ops raise QEngineError
    def __enter__(self) -> Engine: ...
    def __exit__(self, *exc: object) -> None: ...
    def copy(self) -> Engine: ...             # Raises UnsupportedCapabilityError if not supported

    # ---- Introspection properties
    @property
    def backend(self) -> str: ...             # Resolved backend name, e.g. "rust-cpu", "metal", "cuda"
    @property
    def capabilities(self) -> Capabilities: ...
    @property
    def precision(self) -> str: ...           # Resolved precision: "double" or "spfp"
    @property
    def config(self) -> Config: ...           # Frozen current settings snapshot
    @property
    def n_atoms(self) -> int: ...
    @property
    def n_states(self) -> int: ...
    @property
    def runs(self) -> int: ...                # Completed run() count (0 before first run)
    @property
    def log(self) -> str: ...                 # Last run log ("" if unavailable/before first run)
    @property
    def lambdas(self) -> np.ndarray: ...      # (n_states,) float64
    @property
    def temperature(self) -> float: ...
    @property
    def stepsize(self) -> float: ...
    @property
    def rest_scale(self) -> float: ...
    @property
    def foreign_lambdas(self) -> np.ndarray: ...  # (n_targets,) float64
    @property
    def foreign_rest(self) -> np.ndarray: ...     # (n_targets,) float64

    # ---- Dynamics & single-point
    def update_config(self, **changes: Any) -> None: ...
    def run(self, steps: int | None = None) -> RunResult: ...
    def compute(self, istep: int = 0) -> FrameEnergies: ...  # UnsupportedCapabilityError on qgpu

    # ---- State & restarts
    def get_state(self) -> State: ...
    def set_state(self, state: Mapping[str, Any]) -> None: ...
    def coordinates(self, atoms: Sequence[int] | np.ndarray | None = None) -> np.ndarray: ...
    def load_restart(self, path: str | os.PathLike[str]) -> None: ...
    def write_restart(self, path: str | os.PathLike[str]) -> Path: ...
```

**Error-Recovery & Atomicity Semantics:**
- `update_config()` MUST validate all parameters before mutating engine state; a rejected
  `update_config()` leaves the engine healthy and unchanged on every backend.
- After `run()` raises `ConstraintError` or `DeviceError`:
  - `rust` leaves the engine state at the pre-`run()` snapshot and remains directly usable.
  - `qgpu` (`bindings.cpp`) marks its native handle `broken_ = true` and requires `set_state()`
    or `load_restart()` before further calls. Portable callers MUST call `set_state()` /
    `load_restart()` (or recreate the engine) after catching a runtime error from `run()`.
- `run(steps=N)`: if `steps is not None`, updates `steps` via `update_config(steps=steps)` before
  running (matching `rustfep.Engine.run(steps=...)`; QGPU's `Engine.run()` takes no `steps` arg,
  so the `qgpu` adapter applies `update_config(steps=steps)` first).
- `coordinates(atoms=None)`: returns `(len(atoms), 3)` (or `(n_atoms, 3)` when `atoms is None`)
  with dtype `np.float32`, 0-based indices.

### 3.7 `RunResult` and `FrameEnergies` (`q_engine.results`)

All energies are in **kcal/mol**, temperatures in **K**, coordinates in **Å**, forces in
**kcal/(mol·Å)**, `stepsize` in **fs**, `time_ps` in **ps**.

```python
@dataclass(frozen=True, eq=False)
class RunResult:
    # ---- Core fields (guaranteed non-None on EVERY backend)
    lambdas: np.ndarray                         # (n_states,) float64
    steps: np.ndarray                           # (n_frames,) int64   [normalized from int32 on qgpu]
    q_energy: np.ndarray                        # (n_frames, n_states) float64
    upot: np.ndarray                            # (n_frames,) float64
    ukin: np.ndarray                            # (n_frames,) float64
    utot: np.ndarray                            # (n_frames,) float64
    final_q: np.ndarray                         # (n_states,) float64
    final_upot: float
    final_ukin: float
    final_utot: float
    n_steps: int
    stepsize: float                             # fs
    rest_scale: float = 1.0

    # ---- Foreign work (None iff n_targets == 0 on EVERY backend!)
    foreign_lambdas: np.ndarray | None = None   # (n_targets,) float64
    foreign_work: np.ndarray | None = None      # (n_frames, n_targets) float64
    final_foreign_work: np.ndarray | None = None  # (n_targets,) float64
    foreign_rest: np.ndarray | None = None      # (n_targets,) float64

    # ---- Extended fields (populated by rust; None on qgpu unless later exposed)
    time_ps: np.ndarray | None = None           # (n_frames,) float64
    temperature: np.ndarray | None = None       # (n_frames,) float64
    tfree: np.ndarray | None = None
    tfree_solute: np.ndarray | None = None
    tfree_solvent: np.ndarray | None = None
    q_terms: np.ndarray | None = None           # (n_frames, n_states, n_q_terms)
    system_terms: np.ndarray | None = None      # (n_frames, n_sys_terms)
    final_temperature: float | None = None
    final_tfree: float | None = None
    final_tfree_solute: float | None = None
    final_tfree_solvent: float | None = None
    final_q_terms: np.ndarray | None = None
    final_system_terms: np.ndarray | None = None
    softcore_method: str | None = None
    softcore_parameters: tuple[float, ...] | None = None
    neq_work: float | None = None
    neq_lambda: np.ndarray | None = None
    neq_dudl: np.ndarray | None = None
    neq_work_frames: np.ndarray | None = None
    log: str = field(default="", repr=False)
    _backend_result: Any = field(default=None, repr=False)  # native RunResult handle
```

**Canonical Normalization Rules for `RunResult`:**
1. **`steps` dtype is always `np.int64`** (`qgpu` returns `int32`; adapter casts to `int64`).
2. **Foreign-work empty convention:** When no foreign targets are configured (`n_targets == 0`),
   `foreign_lambdas`, `foreign_work`, `final_foreign_work`, and `foreign_rest` MUST all be
   `None` (the `qgpu` adapter converts empty 0-length arrays from `bindings.cpp` to `None`).
   When `n_targets > 0`, all four are `np.float64` arrays of shapes `(n_targets,)`,
   `(n_frames, n_targets)`, `(n_targets,)`, and `(n_targets,)`.
3. **Helper properties & methods on `RunResult`:**
   - `n_frames -> int` (`len(self.steps)`)
   - `n_states -> int` (`len(self.lambdas)`)
   - `n_targets -> int` (`0 if self.foreign_work is None else self.foreign_work.shape[1]`)
   - `has_rest -> bool` (`self.rest_scale != 1.0 or (self.foreign_rest is not None and bool(np.any(self.foreign_rest != 1.0)))`)
   - `append_csv(path, run, if_exists="error")`: delegates to `rustfep` native `Frames.append` when
     backed by `rust`; on `qgpu`, writes a compatible minimal energy-table CSV or raises
     `UnsupportedCapabilityError` if full breakdown columns are absent (explicitly documented).
   - `energy_file_bytes() -> bytes` / `write_energy_file(path)`: delegates to `rustfep` when
     available; on `qgpu`, reads the staged `.en` file bytes if produced.

---

## 4. `WorkerPool` Protocol (Multi-Window HREX & Parallel Walks)

### 4.1 Motivation

Multi-window workflows (HREX, parallel lambda equilibration, replica ensembles) previously
diverged sharply between engines:
- `qgpu` spawned one OS subprocess per window via `multiprocessing.get_context("spawn")`
  (`fep.async_engine.AsyncEngine` / `qgpu.hrex.Workers`) because CUDA contexts cannot survive
  `fork` and multiple processes share a GPU via NVIDIA MPS or span multiple GPUs.
- `rustfep.qgpu_compat` injected a `sys.meta_path` import hook to hijack `fep.async_engine` and
  replace it with `InProcessAsyncEngine` so `rust` would not spawn N processes each spinning up
  a full Rayon thread pool (causing N × T thread oversubscription).

In `q_engine`, **`WorkerPool` is a first-class protocol on every backend**, completely
eliminating `sys.meta_path` / `sys.modules` monkey-patching.

### 4.2 Protocol Definition (`q_engine.protocol`)

```python
class AsyncWorker(Protocol):
    """One addressable simulation worker inside a WorkerPool."""

    @property
    def config(self) -> Config: ...
    @property
    def n_atoms(self) -> int: ...
    @property
    def n_states(self) -> int: ...

    def update_config(self, **changes: Any) -> None: ...
    def set_state(self, state: Mapping[str, Any]) -> None: ...
    def get_state(self) -> State: ...
    def load_restart(self, path: str | os.PathLike[str]) -> None: ...
    def coordinates(self, atoms: Sequence[int] | np.ndarray | None = None) -> np.ndarray: ...
    def run(self, steps: int | None = None) -> Future[RunResult]: ...
    def close(self) -> None: ...


class WorkerPool(Protocol):
    """Managed collection of N workers sharing a backend-optimal execution strategy."""

    @property
    def backend(self) -> str: ...
    @property
    def precision(self) -> str: ...
    @property
    def workers(self) -> Sequence[AsyncWorker]: ...

    def __len__(self) -> int: ...
    def __getitem__(self, index: int) -> AsyncWorker: ...
    def __iter__(self) -> Iterator[AsyncWorker]: ...
    def __enter__(self) -> WorkerPool: ...
    def __exit__(self, *exc: object) -> None: ...

    def submit_all(self, steps: int | None = None) -> list[Future[RunResult]]: ...
    def run_all(self, steps: int | None = None) -> list[RunResult]: ...
    def close(self) -> None: ...
```

### 4.3 Factory Entry Point

Top-level helper in `q_engine` (and on `BackendDescriptor.worker_pool_factory`):

```python
def create_worker_pool(
    config: Config | str | os.PathLike[str],
    n_workers: int,
    *,
    backend: str = "auto",
    precision: str = "auto",
    devices: Sequence[int] | None = None,
    max_concurrent: int | None = None,
    workdir: str | os.PathLike[str] | None = None,
    log_dir: str | os.PathLike[str] | None = None,
) -> WorkerPool:
    ...
```

Requirements:
- `n_workers < 1` raises `InputError`.
- `close()` is idempotent and releases all native handles, subprocesses, and scratch directories.
- On `worker.run()`, calling any synchronous method (`get_state`, `set_state`, `update_config`,
  `coordinates`, `load_restart`) on that same worker MUST implicitly wait for its pending `Future`
  to settle first (matching `fep.async_engine.AsyncEngine._call`).

### 4.4 Backend Execution Strategies

1. **`rust` (`rust-cpu` & `metal`) — `InProcessWorkerPool`:**
   - Constructs **one** prototype `RustEngineAdapter` from `config` (parsing topology and FEP
     files once) and clones `n_workers` independent engines in memory via `Engine.copy()`.
   - Zero `multiprocessing` subprocesses, zero `sys.meta_path` hooks.
   - **Concurrency & Thread-Oversubscription Prevention:**
     - If `max_concurrent` is `None`:
       - When `rustfep.threads() > 1` (or `backend == "metal"`), execute `run()` calls
         sequentially (`max_concurrent = 1`) on the shared Rayon thread pool / Metal command queue
         so each MD block runs at full multi-threaded/GPU speed with zero oversubscription.
       - When `rustfep.threads() == 1` and `backend == "rust-cpu"`, `NativeEngine::run` releases
         the Python GIL (`py.detach(...)`), so `max_concurrent` defaults to
         `min(n_workers, os.cpu_count() or 1)` via a `ThreadPoolExecutor` — enabling true
         multi-window CPU parallelism without process duplication!
     - Each `worker.run()` returns a `concurrent.futures.Future[RunResult]`.

2. **`qgpu` (`cuda` & `hip`) — `ProcessWorkerPool`:**
   - Spawns `n_workers` daemon child processes using `multiprocessing.get_context("spawn")`
     (never `fork`, since CUDA/HIP contexts cannot survive `fork`).
   - Assigns device `devices[i % len(devices)]` to worker `i` (default `devices=(0,)`).
   - Redirects child stdout (`fd 1`) to `log_dir / f"worker_{i}.log"` if `log_dir` is given,
     else `os.devnull`, matching `fep/async_engine.py`.
   - Throttles concurrent `run()` IPC requests via a shared `ThreadPoolExecutor(max_workers=max_concurrent or 10)`.
   - Converts pipe `EOFError` / `BrokenPipeError` into `WorkerDiedError`.
   - **In-Memory Energy Scratch Staging:** When a workflow calls `update_config(energy=E, energy_file="")`
     with `E > 0`, each `qgpu` worker stages a private per-worker scratch `.en` path inside a
     pool-owned temporary directory, runs, reads results from `last_energies()`, and unlinks the
     temp files on `close()` — allowing `q_engine.workflows` (e.g. `HREX`, `LambdaWalk`) to run
     identically on `rust` and `qgpu` without conditional file-management branches.

---

## 5. Exact Method & Field Signature Mapping (`rustfep` vs `qgpu` vs `q_engine`)

### 5.1 Engine Lifecycle, Properties & Methods

| Operation | `rustfep.Engine` | `qgpu.Engine` (`feature/qgpu` / `+fep_workflow`) | `q_engine.Engine` (Unified) | Adapter Notes |
|---|---|---|---|---|
| Constructor | `Engine(inp, workdir=None, *, device=0, precision="double", log=None)` | `Engine(config: Config, device=0, precision="double")` | `Engine(inp, *, backend="auto", precision="auto", device=0, workdir=None, log=None)` | `qgpu` adapter resolves path/text via `Config.from_inp` if `inp` is not `Config`. |
| `from_inp` | `Engine.from_inp(path, workdir=None, *, device=0, precision="double", log=None)` | *(none; use `Engine(Config.from_inp(path))`)* | `Engine.from_inp(path, *, backend="auto", precision="auto", device=0, workdir=None, log=None)` | Unified classmethod on `q_engine.Engine`. |
| `close()` / `with` | `close()`, `__enter__`, `__exit__` | *(none on `Engine`; only on `AsyncEngine`)* | `close()` (idempotent), `__enter__`, `__exit__` | `qgpu` adapter drops `self._native = None` and cleans scratch dir. |
| `copy()` | `engine.copy() -> Engine` | *(unsupported)* | `engine.copy() -> Engine` | Raises `UnsupportedCapabilityError` on `qgpu`. |
| `backend` | *(n/a)* | *(n/a)* | `engine.backend -> str` | `"rust-cpu"`, `"metal"`, `"cuda"`, `"hip"`, etc. |
| `capabilities` | *(n/a)* | *(n/a)* | `engine.capabilities -> Capabilities` | From `BackendDescriptor.capabilities`. |
| `precision` | `engine.precision -> "double"` | `engine.precision -> "double" \| "spfp"` | `engine.precision -> "double" \| "spfp"` | Resolved precision (never `"auto"`). |
| `config` | `engine.config -> rustfep.Config` | `engine.config -> qgpu.Config` | `engine.config -> q_engine.Config` | Frozen snapshot converted to `q_engine.Config`. |
| `n_atoms` | `engine.n_atoms -> int` | `engine.n_atoms -> int` | `engine.n_atoms -> int` | Direct delegation. |
| `n_states` | `engine.n_states -> int` | `engine._native.n_states` *(not exposed as property on `qgpu.Engine`!)* | `engine.n_states -> int` | `qgpu` adapter reads `len(self._eng.config.lambdas)` or `self._eng._native.n_states`. |
| `runs` | `engine.runs -> int` | *(not tracked)* | `engine.runs -> int` | Tracked in adapter (starts at `0`, increments per successful `run()`). |
| `log` | `engine.log -> str` | *(prints to C++ stdout)* | `engine.log -> str` | `""` before first run (and on `qgpu` unless captured). |
| `lambdas` | `engine.lambdas -> np.ndarray` | `engine.config.lambdas -> tuple` | `engine.lambdas -> np.ndarray` (`float64`) | `qgpu` adapter wraps `np.asarray(cfg.lambdas, dtype=np.float64)`. |
| `temperature` / `stepsize` / `rest_scale` | Properties on `Engine` | Attributes on `engine.config` | Properties on `Engine` (`float`) | `qgpu` adapter delegates to `self.config.<attr>`. |
| `foreign_lambdas` / `foreign_rest` | Properties returning `np.ndarray` | Tuples on `engine.config` | Properties returning `np.ndarray` (`float64`) | `qgpu` adapter wraps `np.asarray(..., dtype=np.float64)`. |
| `update_config(**kw)` | Explicit kwargs + `**settings` (accepts `seed`, `initial_temperature`, `hmr*`, `shake_*`, `non_bond`) | Keyword-only matching `_FIELDS - FIXED` (strict check at import!) | Unified kwargs (validates capability & mutability) | Changing `FIXED` fields on `qgpu` raises `UnsupportedCapabilityError`; changing `langevin_*` on `feature/qgpu` (without workflow merge) raises `UnsupportedCapabilityError`. |
| `run(steps=None)` | `run(steps=None) -> RunResult` | `run() -> RunResult` *(no `steps` arg!)* | `run(steps=None) -> RunResult` | `qgpu` adapter calls `update_config(steps=steps)` when `steps is not None`. |
| `compute(istep=0)` | `compute(istep=0) -> FrameEnergies` | *(unsupported)* | `compute(istep=0) -> FrameEnergies` | Raises `UnsupportedCapabilityError` on `qgpu`. |
| `get_state()` | `{"coords", "velocities", "box", "theta_corr"}` (`theta_corr` may be `None`!) | `{"coords", "velocities", "theta_corr"}` (no `"box"`; `theta_corr` always 1D `f64` ndarray) | `State` with all 4 keys; `theta_corr` ALWAYS 1D `f64` `(n_shells,)`, `box` `None` or `(L, C)` | `rust` adapter converts `None` `theta_corr` → `np.empty(0, float64)`. `qgpu` adapter adds `"box": None`. |
| `set_state(state)` | Partial dict ok; validates finite & shapes; `theta_corr` rejects non-f32 exact values | Requires all 3 keys (`coords`, `velocities`, `theta_corr`); no `isfinite` check; clears `broken_` | Partial dict ok; validates finite & shapes on all backends | `qgpu` adapter merges partial dict with `get_state()`, checks `np.isfinite`, rejects non-None `box`. `rust` adapter maps empty `(0,)` `theta_corr` to `None` when `n_shells == 0`. |
| `coordinates(atoms=None)` | `coordinates(atoms=None) -> float32 (n, 3)` | *(only on `AsyncEngine._coordinates`, requires non-None `atoms`)* | `coordinates(atoms=None) -> float32 (n, 3)` | `qgpu` adapter slices `self.get_state()["coords"]` and casts to `float32`. |
| `load_restart(path)` | `load_restart(path)` (relative to `workdir`) | *(missing on `feature/qgpu`; present on `feature/qgpu_fep_workflow` as `load_restart(path)`)* | `load_restart(path)` | On `feature/qgpu` without native `load_restart`, adapter parses Q Fortran binary `.re` in Python and calls `set_state()`! |
| `write_restart(path)` | `write_restart(path) -> Path` | *(not exposed natively)* | `write_restart(path) -> Path` | `rust` uses `restart_bytes()`; `qgpu` adapter writes standard Q Fortran binary `.re` from `get_state()` (coords, velocities, optional theta_corr). |
| `positions`, `velocities`, `box`, `theta_corr` | Read/write properties | *(not on `qgpu.Engine`)* | Read/write properties delegating to `get_state()`/`set_state()` | Consistent across both backends. |

### 5.2 Complete `Config` Field Mapping Table

| `q_engine.Config` Field | Mutability (`FIXED` in `qgpu`) | `.inp` Section / Key | Type | `rustfep` | `qgpu` (`feature/qgpu`) | `qgpu` (`+fep_workflow`) | Notes |
|---|---|---|---|---|---|---|---|
| `topology` | Fixed | `[files] topology` | `str` | Yes | Yes | Yes | Resolved to abs path in `from_inp` |
| `fep` | Fixed | `[files] fep` | `str` | Yes | Yes | Yes | `""` = no FEP file |
| `restart` | Fixed | `[files] restart` | `str` | Yes | Yes | Yes | `""` = fresh start from topology |
| `seed` | Fixed (`qgpu`) / Mutable (`rust`) | `[MD] random_seed` | `int \| None` | Yes | Yes | Yes | Requires `initial_temperature` to draw velocities |
| `initial_temperature` | Fixed (`qgpu`) / Mutable (`rust`) | `[MD] initial_temperature` | `float \| None` | Yes | Yes | Yes | `None` = keep restart velocities |
| `shell_radius` | Fixed | `[sphere] shell_radius` | `float \| None` | Yes | Yes | Yes | |
| `exclude_bonded` | Fixed | `[sphere] exclude_bonded` | `bool \| None` | Yes | Yes | Yes | |
| `solute_solute` | Fixed | `[cut-offs] solute_solute` | `float \| None` | Yes | Yes | Yes | |
| `solvent_solvent` | Fixed | `[cut-offs] solvent_solvent` | `float \| None` | Yes | Yes | Yes | |
| `solute_solvent` | Fixed | `[cut-offs] solute_solvent` | `float \| None` | Yes | Yes | Yes | |
| `q_atom` | Fixed | `[cut-offs] q_atom` | `float \| None` | Yes | Yes | Yes | |
| `lrf` | Fixed | `[MD] lrf` | `bool \| None` | Yes | Yes | Yes | |
| `lrf_cutoff` | Fixed | `[cut-offs] lrf` | `float \| None` | Yes | Yes | Yes | |
| `radial_force` | Fixed | `[solvent] radial_force` | `float \| None` | Yes | Yes | Yes | |
| `polarisation` | Fixed | `[solvent] polarization` / `polarisation` | `bool \| None` | Yes | Yes | Yes | Note US/UK spelling handled by adapters (`rust` writes `polarization`, `qgpu` writes `polarisation`) |
| `polarisation_force` | Fixed | `[solvent] polarization_force` / `polarisation_force` | `float \| None` | Yes | Yes | Yes | Same spelling note |
| `charge_correction` | Fixed | `[solvent] charge_correction` | `bool \| None` | Yes | Yes | Yes | Defaults to `polarisation` if unset |
| `non_bond` | Fixed (`qgpu`) / Mutable (`rust`) | `[intervals] non_bond` | `int \| None` | Yes | Yes | Yes | |
| `hmr` | Fixed (`qgpu`) / Mutable (`rust`) | `[MD] hmr` | `bool \| None` | Yes | Yes | Yes | |
| `hmr_target_mass` | Fixed (`qgpu`) / Mutable (`rust`) | `[MD] hmr_target_mass` | `float \| None` | Yes | Yes | Yes | Default `3.024` |
| `solute_constraint_algorithm` | Fixed | `[MD] constraint_algorithm` (1st) | `str \| None` | Yes | Yes | Yes | Must be set together with `solvent_constraint_algorithm` (`"shake" \| "lincs"`) |
| `solvent_constraint_algorithm` | Fixed | `[MD] constraint_algorithm` (2nd) | `str \| None` | Yes | Yes | Yes | `"shake" \| "lincs" \| "settle"` |
| `steps` | Mutable | `[MD] steps` | `int \| None` | Yes | Yes | Yes | `>= 0` |
| `stepsize` | Mutable | `[MD] stepsize` | `float \| None` | Yes | Yes | Yes | `> 0` (fs) |
| `temperature` | Mutable | `[MD] temperature` | `float \| None` | Yes | Yes | Yes | `> 0` (K) |
| `thermostat` | Mutable | `[MD] thermostat` | `str \| None` | `"berendsen"` only* | `"berendsen"` | `"berendsen" \| "langevin"` | *`rust` parses `"langevin"` but rejects until PR #40 lands |
| `bath_coupling` | Mutable | `[MD] bath_coupling` | `float \| None` | Yes | Yes | Yes | fs |
| `langevin_friction` | Mutable | `[MD] langevin_friction` | `float \| None` | Parsed (unused) | **No** | Yes | 1/ps; omitted when passing to `feature/qgpu` if unsupported |
| `langevin_seed` | Mutable | `[MD] langevin_seed` | `int \| None` | Parsed (unused) | **No** | Yes | Omitted when passing to `feature/qgpu` if unsupported |
| `constrain_solvent` | Mutable | `[MD] constrain_solvent` / `shake_solvent` | `bool \| None` | Yes | Yes | Yes | |
| `constrain_solute` | Mutable | `[MD] constrain_solute` / `shake_solute` | `bool \| None` | Yes | Yes | Yes | |
| `constrain_hydrogens` | Mutable | `[MD] constrain_hydrogens` / `shake_hydrogens` | `bool \| None` | Yes | Yes | Yes | |
| `separate_scaling` | Mutable | `[MD] separate_scaling` | `bool \| None` | Yes | Yes | Yes | |
| `shell_force` | Mutable | `[sphere] shell_force` | `float \| None` | Yes | Yes | Yes | |
| `lambdas` | Mutable | `[lambdas]` | `tuple[float, ...] \| None` | Yes | Yes | Yes | Length must match `n_states` |
| `foreign_lambdas` | Mutable | `[foreign_lambdas]` | `tuple[float, ...]` | Yes | Yes | Yes | Changing without `foreign_rest` resets `foreign_rest=()` |
| `rest_scale` | Mutable | `[MD] rest_scale` | `float` | Yes | Yes | Yes | Default `1.0` |
| `foreign_rest` | Mutable | `[foreign_rest]` | `tuple[float, ...]` | Yes | Yes | Yes | Empty = all `1.0` |
| `seq_restraints` | Mutable | `[sequence_restraints]` | `tuple[SeqRestraint, ...]` | Yes | Yes | Yes | |
| `dist_restraints` | Mutable | `[distance_restraints]` | `tuple[DistRestraint, ...]` | Yes | Yes | Yes | |
| `ang_restraints` | Mutable | `[angle_restraints]` | `tuple[AngRestraint, ...]` | Yes | Yes | Yes | |
| `wall_restraints` | Mutable | `[wall_restraints]` | `tuple[WallRestraint, ...]` | Yes | Yes | Yes | |
| `pos_restraints` | Mutable | `[atom_restraints]` | `tuple[PosRestraint, ...]` | Yes | Yes | Yes | |
| `output` | Mutable | `[intervals] output` | `int \| None` | Yes | Yes | Yes | |
| `energy` | Mutable | `[intervals] energy` | `int \| None` | Yes | Yes | Yes | `qgpu` requires `energy_file` natively; adapter stages scratch if `""` |
| `trajectory` | Mutable | `[intervals] trajectory` | `int \| None` | Yes | Yes | Yes | `> 0` requires `trajectory_file` on `qgpu` |
| `energy_file` | Mutable | `[files] energy` | `str` | Yes | Yes | Yes | `""` = in-memory only |
| `trajectory_file` | Mutable | `[files] trajectory` | `str` | Yes | Yes | Yes | `""` = none |
| `final_file` | Mutable | `[files] final` | `str` | Yes | Yes | Yes | `""` = none |
| `trajectory_atoms` | Mutable | `[trajectory_atoms]` | `str` | Yes | Yes | Yes | `""` = default mask |

### 5.3 Restraint Dataclasses Mapping

All 6 dataclasses share **identical field names, positional orders, and defaults** in `rustfep`,
`qgpu`, and `q_engine`:

| Class | Fields & Defaults |
|---|---|
| `Coord` | `x: float = 0.0, y: float = 0.0, z: float = 0.0` |
| `SeqRestraint` | `ai: int, aj: int, k: float, ih: bool = False, to_center: int = 0` |
| `PosRestraint` | `a: int, ipsi: int, x: Coord, k: Coord` *(coerces 3-tuples to `Coord`)* |
| `DistRestraint` | `ai: int, aj: int, d1: float, d2: float, k: float, ipsi: int = 0` |
| `AngRestraint` | `ai: int, aj: int, ak: int, ipsi: int, ang: float, k: float` |
| `WallRestraint` | `ai: int, aj: int, d: float, k: float, a_morse: float, d_morse: float, ih: bool = False` |

### 5.4 `RunResult` Field Mapping

| Field | `rustfep.RunResult` | `qgpu.RunResult` | `q_engine.RunResult` |
|---|---|---|---|
| `lambdas` | `(n_states,) float64` | `(n_states,) float64` | `(n_states,) float64` |
| `steps` | `(n_frames,) int64` | `(n_frames,) int32` | `(n_frames,) int64` |
| `q_energy` | `(n_frames, n_states) float64` | `(n_frames, n_states) float64` | `(n_frames, n_states) float64` |
| `upot`, `ukin`, `utot` | `(n_frames,) float64` | `(n_frames,) float64` | `(n_frames,) float64` |
| `final_q` | `(n_states,) float64` | `(n_states,) float64` | `(n_states,) float64` |
| `final_upot`, `final_ukin`, `final_utot` | `float` | `float` | `float` |
| `foreign_lambdas` | `(M,) float64 \| None` | `(M,) float64` (`(0,)` if none) | `(M,) float64 \| None` (`None` if `M == 0`) |
| `foreign_work` | `(n_frames, M) float64 \| None` | `(n_frames, M) float64` (`(n, 0)` if none) | `(n_frames, M) float64 \| None` (`None` if `M == 0`) |
| `final_foreign_work` | `(M,) float64 \| None` | `(M,) float64` (`(0,)` if none) | `(M,) float64 \| None` (`None` if `M == 0`) |
| `rest_scale` | `float` | *(from `engine.config.rest_scale`)* | `float` |
| `foreign_rest` | `(M,) float64 \| None` | *(from `engine.config.foreign_rest`)* | `(M,) float64 \| None` (`None` if `M == 0`) |
| `n_steps`, `stepsize` | `int`, `float` | *(from `engine.config.steps`, `stepsize`)* | `int`, `float` |
| `time_ps`, `temperature`, `tfree*`, `q_terms`, `system_terms`, `final_*`, `softcore_*`, `neq_*`, `log` | Populated | *(not present)* | Optional (`None` / `""` on `qgpu`) |

### 5.5 Analysis Re-Exports (`q_engine.analysis`)

Because `q-engine-rust` provides Fortran-free, byte-exact Q analysis routines in Rust:
- `q_engine.analysis.qfep(inp, energies=None, workdir=None, energies_csv=True) -> str`
  - Accepts `q_engine.RunResult`, `rustfep.RunResult`, `bytes`, or file paths in `energies`.
  - Delegates to `rustfep.qfep` (raising `BackendUnavailableError` if `rustfep` is not installed,
    and wrapping `rustfep.QfepError` as `q_engine.errors.QfepError`).
- `q_engine.analysis.foreign_bar(tables, temperature=298.0, skip=None, stride=1) -> dict`
  - Delegates to `rustfep.foreign_bar`.
- `q_engine.analysis.read_energy_file(source, n_states, n_offdiag=0) -> dict`
  - Delegates to `rustfep.read_energy_file`.
- `q_engine.analysis.table_columns(n_states, n_targets=0, neq=False, rest=False) -> list[str]`
  - Delegates to `rustfep.table_columns`.

---

## 6. Subtle Native-Binding Edge Cases (`bindings.cpp` & `lib.rs`)

Implementers of Wave 3 adapters (`python/src/q_engine/backends/rust.py` and `qgpu.py`) MUST
account for these verified edge cases in the native extensions:

1. **`theta_corr` shape and precision (`lib.rs:266-322` vs `bindings.cpp:220-245`):**
   - `theta_corr` is **1D** of shape `(n_shells,)` (so `(0,)` for 0 water shells), NOT `(0, 3)`.
   - `rustfep`'s `NativeEngine::get_state` returns `None` when 0 shells; `NativeEngine::set_state`
     rejects `Some(vec![])` when `self.state.theta_corr.is_none()` and rejects any `f64` value
     that does not round-trip losslessly through `f32` (`f64::from(v as f32) != v`).
   - `qgpu`'s `bindings.cpp` always returns a 1D `float64` array (`(0,)` for 0 shells) and takes
     `std::vector<double>` (requiring `list(arr)` conversion in Python).
2. **`qgpu` `Engine` broken-state latch (`bindings.cpp:253-266`):**
   - Any exception inside `configure()`, `run()`, or `get_state()` sets `broken_ = true`; every
     subsequent call fails with `QgpuError` until `set_state()` or `load_restart()` succeeds.
   - `validate_stage(stage)` runs *before* `call(...)` in `configure()`, so invalid stage configs
     do not trip `broken_`.
3. **`qgpu` `read_inp()` extension check (`bindings.cpp:33`):**
   - `abs_inp()` throws `InputError` if `p.extension() != ".inp"`.
4. **`qgpu` `steps` dtype & empty foreign arrays (`bindings.cpp:160, 191-193`):**
   - `last_energies()["steps"]` is `int32` (must cast to `int64`).
   - `foreign_lambdas`, `foreign_work`, `final_foreign_work` are 0-width `ndarray`s when unused
     (must normalize to `None` when `k == 0`).
5. **`qgpu` `Engine` property & branch differences (`feature/qgpu` vs `feature/qgpu_fep_workflow`):**
   - `qgpu.Engine` does NOT expose `.n_states` (must read `self._native.n_states` or
     `len(self.config.lambdas)`), `.close()`, `.coordinates()`, or `run(steps=...)`.
   - `feature/qgpu` does NOT yet have `langevin_friction`, `langevin_seed`, or `load_restart()`
     (added in `feature/qgpu_fep_workflow`). The `qgpu` adapter MUST feature-detect these at
     import time so it works cleanly both before and after `feature/qgpu_fep_workflow` merges!
6. **`rustfep` `parse_inp` thermostat & `stepsize`/`bath_coupling` float round-trip (`lib.rs:748-781`):**
   - `input::Thermostat` currently only enables `Berendsen` on `main` (`"langevin"` raises
     `InputError`), even though `langevin_friction` and `langevin_seed` are parsed and returned.
   - `q.dt / tu` and `q.tau_t / tu` lose 1 ULP in `lib.rs::parse_inp` (which is why
     `rustfep/config.py::_parse_inp_exact` re-parses the literal from the `.inp` text).
7. **`rustfep` process-wide `OnceLock` globals (`par.rs:27, 88, 109`):**
   - `THREADS`, `FAST`, and `METAL` are process-wide `OnceLock`s initialized on first use;
     `RUSTFEP_THREADS`, `RUSTFEP_FAST`, and `RUSTFEP_METAL` env vars take precedence.
   - `rustfep._native` calls `set_default_fast(true)` at module import (`lib.rs:850`).
8. **`qgpu` `bindings.cpp` exception module leakage (`bindings.cpp:293-297`):**
   - Both `qgpu._core` and `qgpu._core_spfp` import `qgpu.errors` once and leak pointers on
     purpose to share Python exception classes across both pybind11 modules; therefore `qgpu.errors`
     must remain importable whenever either `_core` module is loaded.
9. **`rustfep` `frames` vs `final_*` in HREX blocks (`rustfep/hrex.py:377-379`):**
   - When `energy` divides `block` evenly, `qdyn` may record steps `energy, 2*energy, ..., block-energy`
     in `frames` and step `block` in `final_*` (or all `block // energy` frames depending on loop
     boundary); HREX workflows must inspect `len(res.foreign_work)` vs `expected_frames` cleanly
     just as `rustfep.hrex._block_samples` does.
