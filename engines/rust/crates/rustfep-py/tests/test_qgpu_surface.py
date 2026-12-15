"""Fixture-free tests for G7 criteria I1 (Python), I2 (API surface) and I3 (compat shim).

Checks the recorded QGPU Python API surface at commit
`cd32f09f44a5c4b46cf3ad323c1325e2adc4f685` (`qusers/Q`, branch
`feature/qgpu_fep_workflow`), mechanically verifies with `ast` that every symbol,
attribute, method, and keyword argument used by QGPU's unmodified `fep/*.py`
package (vendored under `scripts/qgpu/qgpu_fep/fep/`) is provided by `rustfep`
and `rustfep.qgpu_compat`, and runs a synthetic end-to-end smoke test of
`rustfep.qgpu_compat.install()` with the unmodified `fep` modules.

Runs either under pytest or directly:
    pytest --noconftest -v crates/rustfep-py/tests/test_qgpu_surface.py
    python -B crates/rustfep-py/tests/test_qgpu_surface.py
"""

import ast
from dataclasses import fields, replace
import inspect
from pathlib import Path
import sys
import tempfile

import numpy as np

import rustfep
from rustfep import (
    FIXED,
    AngRestraint,
    Config,
    ConstraintError,
    Coord,
    CudaError,
    DistRestraint,
    Engine,
    InputError,
    PosRestraint,
    QgpuError,
    RunResult,
    SeqRestraint,
    WallRestraint,
    qgpu_compat,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
VENDORED_FEP_DIR = REPO_ROOT / "scripts" / "qgpu" / "qgpu_fep" / "fep"
QGPU_REF_SRC = REPO_ROOT / ".qgpu-ref" / "qgpu" / "src" / "core" / "python" / "src" / "qgpu"

# ---------------------------------------------------------------------------
# Recorded QGPU Python API surface at cd32f09f44a5c4b46cf3ad323c1325e2adc4f685
# ---------------------------------------------------------------------------

QGPU_EXPORTS = frozenset({
    "Engine",
    "Config",
    "RunResult",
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
})

QGPU_CONFIG_FIXED = frozenset({
    "topology",
    "fep",
    "restart",
    "seed",
    "initial_temperature",
    "shell_radius",
    "exclude_bonded",
    "solute_solute",
    "solvent_solvent",
    "solute_solvent",
    "q_atom",
    "lrf",
    "lrf_cutoff",
    "radial_force",
    "polarisation",
    "polarisation_force",
    "charge_correction",
    "non_bond",
    "hmr",
    "hmr_target_mass",
    "solute_constraint_algorithm",
    "solvent_constraint_algorithm",
})

QGPU_CONFIG_CHANGEABLE = frozenset({
    "steps",
    "stepsize",
    "temperature",
    "thermostat",
    "bath_coupling",
    "langevin_friction",
    "langevin_seed",
    "constrain_solvent",
    "constrain_solute",
    "constrain_hydrogens",
    "separate_scaling",
    "shell_force",
    "lambdas",
    "foreign_lambdas",
    "rest_scale",
    "foreign_rest",
    "seq_restraints",
    "dist_restraints",
    "ang_restraints",
    "wall_restraints",
    "pos_restraints",
    "output",
    "energy",
    "trajectory",
    "energy_file",
    "trajectory_file",
    "final_file",
    "trajectory_atoms",
})

QGPU_CONFIG_FIELDS = QGPU_CONFIG_FIXED | QGPU_CONFIG_CHANGEABLE

QGPU_ENGINE_MEMBERS = frozenset({
    "config",
    "precision",
    "n_atoms",
    "update_config",
    "run",
    "get_state",
    "set_state",
    "load_restart",
    "coordinates",
    "close",
    "__enter__",
    "__exit__",
    "log",
})

QGPU_ASYNC_ENGINE_MEMBERS = frozenset({
    "config",
    "n_atoms",
    "update_config",
    "run",
    "get_state",
    "set_state",
    "load_restart",
    "coordinates",
    "close",
    "__enter__",
    "__exit__",
})

QGPU_RUN_RESULT_FIELDS = frozenset({
    "lambdas",
    "steps",
    "q_energy",
    "upot",
    "ukin",
    "utot",
    "final_q",
    "final_upot",
    "final_ukin",
    "final_utot",
    "foreign_lambdas",
    "foreign_work",
    "final_foreign_work",
})

QGPU_RESTRAINT_FIELDS = {
    "Coord": ("x", "y", "z"),
    "SeqRestraint": ("ai", "aj", "k", "ih", "to_center"),
    "PosRestraint": ("a", "ipsi", "x", "k"),
    "DistRestraint": ("ai", "aj", "d1", "d2", "k", "ipsi"),
    "AngRestraint": ("ai", "aj", "ak", "ipsi", "ang", "k"),
    "WallRestraint": ("ai", "aj", "d", "k", "a_morse", "d_morse", "ih"),
}


# ---------------------------------------------------------------------------
# Synthetic 4-atom Gapsys soft-core test system (fixture-free)
# ---------------------------------------------------------------------------

def _synthetic_topology_text():
    """Minimal 4-atom, 2-molecule Q topology (version 5.06, arithmetic LJ, sphere)."""
    zeros_100 = "0" * 100
    ex_100 = ("1" + "0" * 24) + ("0" * 25) + ("1" + "0" * 24) + ("0" * 25)
    return "\n".join([
        "Q topology file",
        "TITLE    synthetic interop system",
        "VERSION  5.06",
        "FF_TYPE  1",
        "END",
        "4 4",
        "0.0 0.0 0.0  1.0 0.0 0.0  3.5 1.5 0.0  4.5 1.5 0.0",
        "atom codes",
        "1 2 1 2",
        "2 2",
        "1 2 1  3 4 1",
        "1",
        "1  200.0  1.0  C.3",
        "0 0",
        "0",
        "0 0",
        "0",
        "0 0",
        "0 1",
        "4",
        "0.2 -0.2 0.1 -0.1",
        "2 2 1",
        "2 1",
        "1 2",
        "2 3",
        "3 4",
        "2",
        "2",
        "0.5 332.0",
        "masses",
        "12.011 1.008",
        "avdw1",
        "1.8 1.2",
        "bvdw1",
        "0.1 0.05",
        "avdw2",
        "1.8 1.2",
        "bvdw2",
        "0.1 0.05",
        "avdw3",
        "1.8 1.2",
        "bvdw3",
        "0.1 0.05",
        "0",
        "0",
        zeros_100[:80],
        zeros_100[80:],
        "0",
        "2",
        ex_100[:80],
        ex_100[80:],
        "0",
        "2 2",
        "1 3",
        "resnames",
        "MOL1 MOL2",
        "2",
        "1 3",
        "atom type names",
        "C        H       ",
        "sybyl types",
        "C.3   H    ",
        "0",
        "20.0 20.0",
        "0.0 0.0 0.0",
        "0.0 0.0 0.0",
        "0 0",
        "FFFF",
        "",
    ])


def _gapsys_fep_text():
    return "\n".join([
        "[FEP]",
        "states 2",
        "softcore_method gapsys",
        "softcore_use_max_potential off",
        "",
        "[atoms]",
        "1 1",
        "2 2",
        "",
        "[atom_types]",
        "QC   1.8  0.1   1.8  0.1   1.8  0.1   12.011",
        "QH   1.2  0.05  1.2  0.05  1.2  0.05   1.008",
        "DUM  0.0  0.0   0.0  0.0   0.0  0.0    1.008",
        "",
        "[change_atoms]",
        "1 QC QC",
        "2 QH DUM",
        "",
        "[change_charges]",
        "1  0.2  0.0",
        "2 -0.2  0.0",
        "",
        "[softcore]",
        "1 0 0",
        "2 1 0",
        "",
    ])


def _write_synthetic_case(directory: Path):
    top = directory / "dualtop.top"
    fep = directory / "FEP1.fep"
    top.write_text(_synthetic_topology_text())
    fep.write_text(_gapsys_fep_text())
    return top, fep


# ---------------------------------------------------------------------------
# I2: Recorded API surface and AST checks
# ---------------------------------------------------------------------------

def test_recorded_qgpu_api_surface():
    # 1. Module exports & exception hierarchy
    for mod in (rustfep, qgpu_compat):
        missing = [name for name in QGPU_EXPORTS if not hasattr(mod, name)]
        assert not missing, f"{mod.__name__} missing QGPU exports: {missing}"
    assert issubclass(InputError, (QgpuError, ValueError))
    assert issubclass(ConstraintError, (QgpuError, RuntimeError))
    assert issubclass(CudaError, (QgpuError, RuntimeError))

    # 2. Config fields & FIXED
    cfg_fields = {f.name for f in fields(Config) if not f.name.startswith("_")}
    assert QGPU_CONFIG_FIELDS <= cfg_fields, (
        f"Config missing QGPU fields: {sorted(QGPU_CONFIG_FIELDS - cfg_fields)}"
    )
    assert FIXED == QGPU_CONFIG_FIXED, (
        f"FIXED mismatch: extra={sorted(FIXED - QGPU_CONFIG_FIXED)}, "
        f"missing={sorted(QGPU_CONFIG_FIXED - FIXED)}"
    )
    assert hasattr(Config, "from_inp")

    # 3. Engine & InProcessAsyncEngine methods/properties & update_config kwargs
    for cls in (Engine, qgpu_compat.Engine):
        missing = [m for m in QGPU_ENGINE_MEMBERS if not hasattr(cls, m)]
        assert not missing, f"{cls.__qualname__} missing members: {missing}"
    missing_async = [
        m for m in QGPU_ASYNC_ENGINE_MEMBERS if not hasattr(qgpu_compat.InProcessAsyncEngine, m)
    ]
    assert not missing_async, f"InProcessAsyncEngine missing members: {missing_async}"

    update_params = set(inspect.signature(Engine.update_config).parameters)
    missing_kw = QGPU_CONFIG_CHANGEABLE - update_params
    assert not missing_kw, f"Engine.update_config missing explicit kwargs: {sorted(missing_kw)}"

    init_params = set(inspect.signature(Engine.__init__).parameters)
    for kw in ("device", "precision", "log"):
        assert kw in init_params, f"Engine.__init__ missing parameter {kw!r}"

    # 4. RunResult fields
    rr_fields = {f.name for f in fields(RunResult) if not f.name.startswith("_")}
    assert QGPU_RUN_RESULT_FIELDS <= rr_fields, (
        f"RunResult missing QGPU fields: {sorted(QGPU_RUN_RESULT_FIELDS - rr_fields)}"
    )

    # 5. Restraint dataclass fields (name and order)
    restraint_classes = {
        "Coord": Coord,
        "SeqRestraint": SeqRestraint,
        "PosRestraint": PosRestraint,
        "DistRestraint": DistRestraint,
        "AngRestraint": AngRestraint,
        "WallRestraint": WallRestraint,
    }
    for name, want_fields in QGPU_RESTRAINT_FIELDS.items():
        got = tuple(f.name for f in fields(restraint_classes[name]))
        assert got == want_fields, f"{name} fields {got} != {want_fields}"


def test_ast_surface_matches_vendored_qgpu_fep():
    assert VENDORED_FEP_DIR.is_dir(), f"missing vendored fep dir: {VENDORED_FEP_DIR}"
    py_files = sorted(VENDORED_FEP_DIR.glob("*.py"))
    assert len(py_files) == 10, f"expected 10 vendored fep files, found {len(py_files)}"

    qgpu_imports = set()
    config_attrs = set()
    engine_attrs = set()
    update_kwargs = set()
    run_result_attrs = set()

    for path in py_files:
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "qgpu":
                for alias in node.names:
                    qgpu_imports.add(alias.name)
            elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                if node.value.id == "config":
                    config_attrs.add(node.attr)
                elif node.value.id in ("engine", "async_engine"):
                    engine_attrs.add(node.attr)
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if (
                    node.func.attr == "update_config"
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id in ("engine", "async_engine")
                ):
                    for kw in node.keywords:
                        if kw.arg is not None:
                            update_kwargs.add(kw.arg)

        # Track attributes accessed on variables assigned from `engine.run()` / `handle.result()`.
        for fn in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)):
            rr_vars = set()
            for node in ast.walk(fn):
                if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
                    func = node.value.func
                    if (
                        isinstance(func, ast.Attribute)
                        and isinstance(func.value, ast.Name)
                        and (
                            (func.value.id == "engine" and func.attr == "run")
                            or (func.value.id == "handle" and func.attr == "result")
                        )
                    ):
                        for target in node.targets:
                            if isinstance(target, ast.Name):
                                rr_vars.add(target.id)
            if rr_vars:
                for node in ast.walk(fn):
                    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                        if node.value.id in rr_vars:
                            run_result_attrs.add(node.attr)

    assert qgpu_imports == {"Config", "Engine", "CudaError"}
    assert qgpu_imports <= QGPU_EXPORTS

    cfg_fields = {f.name for f in fields(Config) if not f.name.startswith("_")}
    assert config_attrs, "expected fep/ to access Config attributes"
    assert config_attrs <= cfg_fields, f"missing Config attrs: {sorted(config_attrs - cfg_fields)}"

    assert engine_attrs, "expected fep/ to access Engine attributes"
    for cls in (Engine, qgpu_compat.Engine, qgpu_compat.InProcessAsyncEngine):
        missing = [a for a in sorted(engine_attrs) if not hasattr(cls, a)]
        assert not missing, f"{cls.__qualname__} missing fep-used attrs: {missing}"

    update_params = set(inspect.signature(Engine.update_config).parameters)
    assert update_kwargs, "expected fep/ to pass update_config kwargs"
    assert update_kwargs <= update_params, (
        f"Engine.update_config missing fep-used kwargs: {sorted(update_kwargs - update_params)}"
    )

    rr_fields = {f.name for f in fields(RunResult)}
    assert run_result_attrs == {"final_upot", "foreign_work", "final_foreign_work"}
    assert run_result_attrs <= rr_fields

    # When .qgpu-ref is present in a developer worktree, cross-check our recorded tables.
    if QGPU_REF_SRC.is_dir():
        _cross_check_qgpu_ref_ast()


def _cross_check_qgpu_ref_ast():
    cfg_tree = ast.parse((QGPU_REF_SRC / "config.py").read_text())
    ref_cfg_fields = set()
    for node in cfg_tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "Config":
            for stmt in node.body:
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                    if not stmt.target.id.startswith("_"):
                        ref_cfg_fields.add(stmt.target.id)
    assert ref_cfg_fields == QGPU_CONFIG_FIELDS, (
        f"recorded QGPU_CONFIG_FIELDS drifted from .qgpu-ref: "
        f"{ref_cfg_fields ^ QGPU_CONFIG_FIELDS}"
    )

    eng_tree = ast.parse((QGPU_REF_SRC / "engine.py").read_text())
    ref_update_kwargs = set()
    for node in eng_tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "Engine":
            for stmt in node.body:
                if isinstance(stmt, ast.FunctionDef) and stmt.name == "update_config":
                    ref_update_kwargs = {a.arg for a in stmt.args.kwonlyargs}
    assert ref_update_kwargs == QGPU_CONFIG_CHANGEABLE, (
        f"recorded QGPU_CONFIG_CHANGEABLE drifted from .qgpu-ref: "
        f"{ref_update_kwargs ^ QGPU_CONFIG_CHANGEABLE}"
    )

    rr_tree = ast.parse((QGPU_REF_SRC / "energy.py").read_text())
    ref_rr_fields = set()
    for node in rr_tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "RunResult":
            for stmt in node.body:
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                    ref_rr_fields.add(stmt.target.id)
    assert ref_rr_fields == QGPU_RUN_RESULT_FIELDS, (
        f"recorded QGPU_RUN_RESULT_FIELDS drifted from .qgpu-ref: "
        f"{ref_rr_fields ^ QGPU_RUN_RESULT_FIELDS}"
    )


# ---------------------------------------------------------------------------
# I2 functional: Config G1/G2/G5 fields, Engine.close/coordinates/log
# ---------------------------------------------------------------------------

def test_config_g1_g2_g5_fields_and_engine_lifecycle(tmp_path):
    top, fep = _write_synthetic_case(tmp_path)
    # Langevin (G1, PR #40) is parked and rejected cleanly via parse_inp.
    try:
        Config(
            topology=str(top),
            fep=str(fep),
            steps=10,
            stepsize=1.0,
            temperature=300.0,
            initial_temperature=300.0,
            seed=42,
            thermostat="langevin",
            lambdas=(0.5, 0.5),
        )
    except InputError as exc:
        assert "PR #40" in str(exc), f"unexpected error: {exc}"
    else:
        raise AssertionError("thermostat='langevin' must raise InputError referencing PR #40")

    cfg = Config(
        topology=str(top),
        fep=str(fep),
        steps=10,
        stepsize=1.0,
        temperature=300.0,
        initial_temperature=300.0,
        seed=42,
        thermostat="berendsen",
        langevin_friction=1.5,
        langevin_seed=77,
        hmr=True,
        hmr_target_mass=3.0,
        constrain_solvent=False,
        constrain_solute=False,
        constrain_hydrogens=True,
        lambdas=(0.5, 0.5),
        rest_scale=0.8,
        foreign_lambdas=(0.25, 0.75),
        foreign_rest=(0.8, 0.64),
        energy=5,
        output=5,
    )
    assert cfg.thermostat == "berendsen"
    assert cfg.langevin_friction == 1.5
    assert cfg.langevin_seed == 77
    assert cfg.hmr is True
    assert cfg.hmr_target_mass == 3.0
    assert cfg.rest_scale == 0.8
    assert cfg.foreign_lambdas == (0.25, 0.75)
    assert cfg.foreign_rest == (0.8, 0.64)

    cfg2 = replace(cfg, rest_scale=0.64, foreign_rest=(0.64, 1.0))
    assert cfg2.rest_scale == 0.64
    assert cfg2.foreign_rest == (0.64, 1.0)

    log_path = tmp_path / "run.log"
    with Engine(cfg, log=log_path) as eng:
        assert eng.log == ""
        snap = eng.config
        assert snap.thermostat == "berendsen"
        assert snap.langevin_friction == 1.5
        assert snap.langevin_seed == 77
        assert snap.hmr is True
        assert snap.hmr_target_mass == 3.0
        assert snap.rest_scale == 0.8
        assert snap.foreign_lambdas == (0.25, 0.75)
        assert snap.foreign_rest == (0.8, 0.64)

        before = eng.input_text
        try:
            eng.update_config(thermostat="langevin")
        except InputError as exc:
            assert "PR #40" in str(exc), f"unexpected error: {exc}"
        else:
            raise AssertionError("update_config(thermostat='langevin') must raise InputError")
        assert eng.input_text == before

        coords = eng.coordinates([0, 2])
        assert coords.shape == (2, 3) and coords.dtype == np.float32
        all_coords = eng.coordinates()
        assert all_coords.shape == (4, 3) and all_coords.dtype == np.float32

        res = eng.run()
        assert res.foreign_work.shape == (1, 2)
        assert res.final_foreign_work.shape == (2,)
        assert np.all(np.isfinite(res.foreign_work))
        assert np.all(np.isfinite(res.final_foreign_work))
        assert eng.log == res.log and len(eng.log) > 0
        assert log_path.read_text() == res.log

        # Clearing foreign_lambdas also clears foreign_rest (as fep/replicate_exchange.py does).
        eng.update_config(energy=0, energy_file="", foreign_lambdas=(), rest_scale=1.0)
        assert eng.config.foreign_lambdas == ()
        assert eng.config.foreign_rest == ()
        assert eng.config.rest_scale == 1.0

    # close() is idempotent and rejects subsequent calls with QgpuError
    eng.close()
    try:
        eng.run()
    except QgpuError:
        pass
    else:
        raise AssertionError("closed Engine.run() must raise QgpuError")


# ---------------------------------------------------------------------------
# I1 (Python): QGPU literal .inp templates, hyphenated keys, energy=0 + foreign
# ---------------------------------------------------------------------------

def test_qgpu_literal_inp_and_energy_zero_foreign(tmp_path):
    _write_synthetic_case(tmp_path)
    inp_path = tmp_path / "md_0500_0500.inp"
    inp_path.write_text("\n".join([
        "[MD]",
        "steps                      20",
        "stepsize                   1.0",
        "temperature                300.0",
        "thermostat                 langevin",
        "bath-coupling              10.0",
        "langevin-friction          1.2",
        "langevin-seed              99",
        "random-seed                SEED_VAR",
        "hmr                        on",
        "hmr-target-mass            3.0",
        "rest-scale                 0.8",
        "constrain-solvent          off",
        "constrain-solute           off",
        "constrain-hydrogens        on",
        "separate-scaling           on",
        "lrf                        off",
        "",
        "[cut_offs]",
        "solute-solute              10.0",
        "solvent-solvent            10.0",
        "solute-solvent             10.0",
        "q-atom                     99.0",
        "",
        "[sphere]",
        "shell-radius               16.0",
        "shell-force                10.0",
        "exclude-bonded             off",
        "",
        "[intervals]",
        "non-bond                   5",
        "output                     10",
        "energy                     10",
        "trajectory                 0",
        "",
        "[files]",
        "topology                   dualtop.top",
        "fep                        FEP1.fep",
        "",
        "[lambdas]",
        "0.500 0.500",
        "",
        "[foreign-lambdas]",
        "0.250 0.750",
        "",
        "[foreign-rest]",
        "0.8 0.64",
        "",
        "[sequence-restraints]",
        "1 2 1.0 0 1",
        "",
        "[distance-restraints]",
        "1 3 0.0 0.5 0.5 0",
        "",
    ]))

    # A literal QGPU template requesting Langevin is rejected cleanly (PR #40 parked).
    try:
        Config.from_inp(inp_path, restart="", seed=2924, initial_temperature=1.0)
    except InputError as exc:
        assert "PR #40" in str(exc), f"unexpected error: {exc}"
    else:
        raise AssertionError("thermostat langevin template must raise InputError referencing PR #40")

    # Mirrors fep/run_hrex.py::read_config(template, seed): overrides SEED_VAR & clears outputs
    # while leaving foreign_lambdas non-empty and energy=0, selecting Berendsen.
    cfg = Config.from_inp(
        inp_path, thermostat="berendsen", restart="", seed=2924, initial_temperature=1.0
    )
    cfg = replace(
        cfg,
        output=10,
        energy=0,
        energy_file="",
        trajectory=0,
        trajectory_file="",
        final_file="",
    )
    assert cfg.seed == 2924
    assert cfg.thermostat == "berendsen"
    assert cfg.langevin_friction == 1.2
    assert cfg.langevin_seed == 99
    assert cfg.hmr is True and cfg.hmr_target_mass == 3.0
    assert cfg.rest_scale == 0.8
    assert cfg.foreign_lambdas == (0.25, 0.75)
    assert cfg.foreign_rest == (0.8, 0.64)
    assert cfg.final_file == ""
    assert len(cfg.seq_restraints) == 1
    assert len(cfg.dist_restraints) == 1

    with Engine(cfg) as eng:
        res = eng.run()
        assert res.n_frames == 0
        assert res.final_foreign_work is not None
        assert res.final_foreign_work.shape == (2,)
        assert np.all(np.isfinite(res.final_foreign_work))


# ---------------------------------------------------------------------------
# I3: rustfep.qgpu_compat.install() + unmodified QGPU `fep` package smoke test
# ---------------------------------------------------------------------------

def test_qgpu_compat_install_and_unmodified_fep_smoke(tmp_path):
    _write_synthetic_case(tmp_path)
    tpl = tmp_path / "md_0500_0500.inp"
    tpl.write_text("\n".join([
        "[MD]",
        "steps                      20",
        "stepsize                   1.0",
        "temperature                300.0",
        "thermostat                 berendsen",
        "bath_coupling              10.0",
        "langevin_friction          1.0",
        "constrain_solvent          off",
        "constrain_solute           off",
        "constrain_hydrogens        on",
        "lrf                        off",
        "",
        "[cut-offs]",
        "solute_solute              10.0",
        "solvent_solvent            10.0",
        "solute_solvent             10.0",
        "q_atom                     99.0",
        "",
        "[sphere]",
        "shell_radius               16.0",
        "shell_force                10.0",
        "",
        "[intervals]",
        "non_bond                   5",
        "output                     10",
        "energy                     10",
        "",
        "[files]",
        "topology                   dualtop.top",
        "fep                        FEP1.fep",
        "",
        "[lambdas]",
        "0.500 0.500",
        "",
        "[sequence_restraints]",
        "1 2 1.0 0 1",
        "",
        "[distance_restraints]",
        "1 3 0.0 1.0 0.5 0",
        "",
    ]))

    fep_parent = str(VENDORED_FEP_DIR.parent)
    added_path = fep_parent not in sys.path
    if added_path:
        sys.path.insert(0, fep_parent)
    saved_fep_mods = {k: v for k, v in sys.modules.items() if k == "fep" or k.startswith("fep.")}
    for k in list(saved_fep_mods):
        sys.modules.pop(k, None)

    try:
        qgpu_compat.install()
        import qgpu
        assert qgpu is qgpu_compat

        import fep.async_engine as fep_async
        import fep.replicate_exchange as fep_rex
        import fep.run_hrex as fep_run_hrex

        assert fep_async.AsyncEngine is qgpu_compat.InProcessAsyncEngine
        assert fep_run_hrex.AsyncEngine is qgpu_compat.InProcessAsyncEngine

        # Fresh-start Engine with QGPU default precision="spfp" & device=0.
        cfg = fep_run_hrex.read_config(tpl, seed=2924)
        eng = fep_run_hrex.build_engine(cfg, device=0, precision="spfp")
        try:
            start = eng.get_state()
            assert np.any(start["velocities"] != 0.0), "fresh-start velocities must be initialised"
            assert isinstance(start["theta_corr"], np.ndarray)

            # Long (>80-char) output file paths are handled via deferred Python writes.
            long_dir = tmp_path / ("deep_subdir_" * 6)
            long_re = long_dir / "end0.re.unfinished"
            eng.update_config(steps=5, final_file=str(long_re))
            eng.run()
            assert long_re.is_file() and long_re.stat().st_size > 0
            eng.update_config(final_file="")

            # Loading a restart preserves its velocities (does not re-sample at 1 K).
            saved_v = eng.get_state()["velocities"].copy()
            eng2 = qgpu.Engine(cfg, device=0, precision="spfp")
            try:
                eng2.load_restart(long_re)
                assert np.allclose(eng2.get_state()["velocities"], saved_v)
            finally:
                eng2.close()

            # Mini HREX + REST2 chain through unmodified fep.replicate_exchange.
            base_states = [start, start, start]
            chain, states = fep_run_hrex.chain_with_rest((0.0, 0.5, 1.0), base_states, (0.8,))
            assert len(chain) == 5
            engines = [fep_async.AsyncEngine(cfg, device=0, precision="spfp") for _ in chain]
            try:
                res = fep_rex.replica_exchange(
                    engines,
                    cfg,
                    chain,
                    states,
                    tmp_path / "scratch",
                    cycles=2,
                    block=20,
                    energy=10,
                    seed=2924,
                    name="smoke",
                    save=tmp_path / "prod.npz",
                    save_atoms=[0, 1],
                    save_every=1,
                )
            finally:
                for ae in engines:
                    ae.close()

            assert res.work_up.shape == (4, 4)
            assert res.work_down.shape == (4, 4)
            assert res.coords.shape == (2, 5, 2, 3) and res.coords.dtype == np.float32
            assert np.all(np.isfinite(res.work_up))
            assert np.all(np.isfinite(res.work_down))

            loaded = fep_rex.load_result(tmp_path / "prod.npz")
            assert len(loaded.windows) == 5
            fep_rex.save_states(res.states, tmp_path / "states.npz")
            loaded_states = fep_rex.load_states(tmp_path / "states.npz")
            assert len(loaded_states) == 5

            dg = fep_rex.free_energy(res, cfg.temperature)
            assert np.isfinite(dg)
            text = fep_rex.summary(res, cfg.temperature, fep_rex.leg_problems(res, cfg.temperature))
            assert "dG state 1 -> state 2" in text
        finally:
            eng.close()
    finally:
        qgpu_compat.uninstall()
        for k in [m for m in sys.modules if m == "fep" or m.startswith("fep.")]:
            sys.modules.pop(k, None)
        sys.modules.update(saved_fep_mods)
        if added_path and fep_parent in sys.path:
            sys.path.remove(fep_parent)

    assert "qgpu" not in sys.modules


def main():
    tests = [
        test_recorded_qgpu_api_surface,
        test_ast_surface_matches_vendored_qgpu_fep,
        test_config_g1_g2_g5_fields_and_engine_lifecycle,
        test_qgpu_literal_inp_and_energy_zero_foreign,
        test_qgpu_compat_install_and_unmodified_fep_smoke,
    ]
    for fn in tests:
        if "tmp_path" in inspect.signature(fn).parameters:
            with tempfile.TemporaryDirectory() as td:
                fn(Path(td))
        else:
            fn()
        print(f"PASS {fn.__name__}")
    print(f"All {len(tests)} tests passed.")


if __name__ == "__main__":
    main()
