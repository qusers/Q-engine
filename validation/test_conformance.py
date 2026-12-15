"""Shared backend conformance test suite parametrized over available backends."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from q_engine import (
    BackendUnavailableError,
    Config,
    Engine,
    InputError,
    RunResult,
    UnsupportedCapabilityError,
    available_backends,
    create_worker_pool,
)
from q_engine.analysis import qfep
from q_engine.workflows import (
    HREX,
    Equilibrate,
    LambdaWalk,
    Minimize,
    Production,
    Workflow,
    even_windows,
    free_energy,
    hrex,
    prepare,
    run_walk,
)

FIXTURES = Path(__file__).parent / "fixtures"


def _selected_in_process_backends() -> list[str]:
    """Return backends to run in-process in this pytest session.

    Because `rustfep`'s `par::metal()` is a process-wide OnceLock, when both `"metal"`
    and `"rust-cpu"` are installed on macOS we run the primary Rust backend in-process
    and run the full conformance suite for the secondary Rust backend in an isolated
    subprocess (see `test_secondary_rust_backend_conformance_subprocess`).
    """
    override = os.environ.get("Q_ENGINE_CONFORMANCE_BACKENDS", "").strip()
    if override:
        return [b.strip() for b in override.split(",") if b.strip()]
    avail = list(available_backends().keys())
    if "metal" in avail and "rust-cpu" in avail:
        return [b for b in avail if b != "rust-cpu"]
    return avail


IN_PROCESS_BACKENDS = _selected_in_process_backends()


@pytest.fixture
def workdir_fixture(tmp_path: Path) -> Path:
    """Copy synthetic vacuum benzene fixtures into an isolated tmp_path."""
    for fname in ("benzene.top", "benzene.fep", "benzene.inp", "qfep.inp"):
        shutil.copy2(FIXTURES / fname, tmp_path / fname)
    return tmp_path


@pytest.mark.parametrize("backend_name", IN_PROCESS_BACKENDS)
def test_engine_from_inp_fresh_start_and_run(
    backend_name: str, workdir_fixture: Path
) -> None:
    inp_path = workdir_fixture / "benzene.inp"
    with Engine.from_inp(inp_path, backend=backend_name) as eng:
        assert eng.backend == backend_name
        assert eng.precision in eng.capabilities.precisions
        assert eng.n_atoms == 12
        assert eng.n_states == 2
        assert eng.runs == 0
        assert eng.log == ""

        # Fresh-start Maxwell velocity draw happens at __init__ without writing outputs
        st0 = eng.get_state()
        assert st0["coords"].shape == (12, 3)
        assert st0["velocities"].shape == (12, 3)
        assert st0["coords"].dtype == np.float64
        assert st0["velocities"].dtype == np.float64
        assert np.linalg.norm(st0["velocities"]) > 0.0
        assert st0["box"] is None
        assert isinstance(st0["theta_corr"], np.ndarray)
        assert st0["theta_corr"].dtype == np.float64
        assert st0["theta_corr"].shape == (0,)
        assert not (workdir_fixture / "benzene.en").exists()
        assert not (workdir_fixture / "benzene_final.re").exists()

        # Short MD run
        res = eng.run()
        assert isinstance(res, RunResult)
        assert eng.runs == 1
        assert res.n_steps == 20
        assert res.steps.dtype == np.int64
        assert res.n_frames in (3, 4)
        assert res.q_energy.shape == (res.n_frames, 2)
        assert res.lambdas.tolist() == pytest.approx([0.5, 0.5])
        assert res.foreign_lambdas is None
        assert res.foreign_work is None
        assert res.final_foreign_work is None
        assert res.foreign_rest is None
        assert np.isfinite(res.final_upot)
        assert np.isfinite(res.final_ukin)
        assert np.isfinite(res.final_utot)

        # Continuation via update_config(lambdas=..., foreign_lambdas=...)
        eng.update_config(
            lambdas=(0.7, 0.3),
            foreign_lambdas=(0.5, 0.7, 0.9),
            energy=5,
            energy_file="",
        )
        res2 = eng.run(steps=15)
        assert eng.runs == 2
        assert res2.n_steps == 15
        assert res2.steps.dtype == np.int64
        assert res2.lambdas.tolist() == pytest.approx([0.7, 0.3])
        assert res2.foreign_lambdas is not None
        assert res2.foreign_lambdas.tolist() == pytest.approx([0.5, 0.7, 0.9])
        assert res2.foreign_work is not None
        assert res2.foreign_work.shape == (res2.n_frames, 3)
        assert res2.final_foreign_work is not None
        assert res2.final_foreign_work.shape == (3,)
        assert np.all(np.isfinite(res2.foreign_work))
        assert np.all(np.isfinite(res2.final_foreign_work))

        # CSV export & records
        csv_path = workdir_fixture / "table.csv"
        res2.append_csv(csv_path, run="win1")
        assert csv_path.is_file()
        recs = res2.to_records("win1")
        assert len(recs) == res2.n_frames


@pytest.mark.parametrize("backend_name", IN_PROCESS_BACKENDS)
def test_engine_from_config_and_compute(
    backend_name: str, workdir_fixture: Path
) -> None:
    cfg = Config.from_inp(
        workdir_fixture / "benzene.inp",
        steps=10,
        energy=5,
        energy_file="",
        final_file="",
    )
    with Engine(cfg, backend=backend_name) as eng:
        assert eng.config.steps == 10
        assert eng.config.energy_file == ""
        if eng.capabilities.supports_compute:
            fe = eng.compute()
            assert fe.forces.shape == (12, 3)
            assert np.allclose(fe.forces, -fe.gradient)
            assert np.isfinite(fe.upot)
            assert fe.q_energy.shape == (2,)
        else:
            with pytest.raises(UnsupportedCapabilityError):
                eng.compute()


@pytest.mark.parametrize("backend_name", IN_PROCESS_BACKENDS)
def test_state_and_restart_roundtrip(
    backend_name: str, workdir_fixture: Path
) -> None:
    cfg = Config.from_inp(
        workdir_fixture / "benzene.inp",
        steps=10,
        energy=5,
        energy_file="",
        final_file="",
    )
    with Engine(cfg, backend=backend_name) as eng:
        st_before = eng.get_state()
        assert st_before["theta_corr"].shape == (0,)
        assert st_before["theta_corr"].dtype == np.float64

        # Mutating returned state copy must NOT mutate internal engine state
        mutated = st_before["coords"].copy()
        st_before["coords"][:] = 999.0
        assert np.allclose(eng.get_state()["coords"], mutated)

        # Run to advance state, then save restart and restore via set_state & load_restart
        eng.run()
        st_after = eng.get_state()
        assert not np.allclose(st_after["coords"], mutated)

        rst_path = eng.write_restart(workdir_fixture / "checkpoint.re")
        assert rst_path.is_file()

        # Partial set_state restores coords only
        eng.set_state({"coords": mutated})
        assert np.allclose(eng.get_state()["coords"], mutated)
        assert np.allclose(eng.get_state()["velocities"], st_after["velocities"])

        # coordinates() returns float32
        sub = eng.coordinates([0, 5, 11])
        assert sub.dtype == np.float32
        assert sub.shape == (3, 3)
        assert np.allclose(sub, mutated[[0, 5, 11]].astype(np.float32))

        # Invalid state rejected with InputError
        bad = mutated.copy()
        bad[0, 0] = np.nan
        with pytest.raises(InputError):
            eng.set_state({"coords": bad})
        with pytest.raises(InputError):
            eng.set_state({"unknown_key": mutated})

        # load_restart restores coordinates and velocities from checkpoint
        eng.load_restart(rst_path)
        st_reloaded = eng.get_state()
        assert np.allclose(st_reloaded["coords"], st_after["coords"])
        assert np.allclose(st_reloaded["velocities"], st_after["velocities"])


@pytest.mark.parametrize("backend_name", IN_PROCESS_BACKENDS)
def test_long_output_paths_over_80_chars(
    backend_name: str, workdir_fixture: Path
) -> None:
    deep_dir = workdir_fixture / ("deep_subdir_" + "a" * 35) / ("nested_" + "b" * 35)
    deep_dir.mkdir(parents=True, exist_ok=True)
    long_final = deep_dir / "final_state_output.re"
    long_energy = deep_dir / "energy_output_file.en"
    assert len(str(long_final)) > 80
    assert len(str(long_energy)) > 80

    cfg = Config.from_inp(
        workdir_fixture / "benzene.inp",
        steps=10,
        energy=5,
        energy_file="",
        final_file="",
    )
    with Engine(cfg, backend=backend_name) as eng:
        eng.update_config(final_file=str(long_final), energy_file=str(long_energy))
        res = eng.run()
        assert res.n_frames in (1, 2)
        assert long_final.is_file()
        assert long_energy.is_file()


@pytest.mark.parametrize("backend_name", IN_PROCESS_BACKENDS)
def test_workflows_and_worker_pool_and_qfep(
    backend_name: str, workdir_fixture: Path
) -> None:
    cfg = Config.from_inp(
        workdir_fixture / "benzene.inp",
        steps=10,
        energy=5,
        energy_file="",
        final_file="",
    )

    # 1. Composable Workflow (Minimize + Equilibrate + Production + LambdaWalk)
    with Engine(cfg, backend=backend_name) as eng:
        stages = []
        if eng.capabilities.supports_fire:
            stages.append(Minimize(steps=5))
        stages.extend(
            [
                Equilibrate(steps=10, temperature=300.0, lambdas=(0.5, 0.5)),
                Production(steps=10, energy=5, lambdas=(0.5, 0.5)),
                LambdaWalk(
                    lambdas=[(1.0, 0.0), (0.5, 0.5), (0.0, 1.0)],
                    steps=15,
                    energy=5,
                ),
            ]
        )
        wf_res = Workflow(stages).run(eng)
        walk_res = wf_res["lambda_walk"]
        assert len(walk_res) == 3
        assert all(r.n_frames in (2, 3) for r in walk_res.results)

        # 2. q_engine.analysis.qfep directly from in-memory RunResults
        report = qfep(
            workdir_fixture / "qfep.inp",
            energies={
                "w0.en": walk_res[0],
                "w1.en": walk_res[1],
                "w2.en": walk_res[2],
            },
            workdir=workdir_fixture,
            energies_csv=False,
        )
        assert "Qfep" in report or "dG" in report or "Part 1" in report

        # 3. Direct run_walk + HREX
        rw = run_walk(
            eng,
            [(0.9, 0.1), (0.5, 0.5), (0.1, 0.9)],
            steps=10,
            energy=5,
            foreign_neighbors=True,
        )
        assert len(rw) == 3
        assert all(r.foreign_work is not None for r in rw.results)

        hrex_res = HREX(
            windows=even_windows(3),
            cycles=2,
            block=10,
            energy=5,
            prepare_steps=5,
            seed=7,
        ).run(eng)
        assert hrex_res.cycles == 2
        assert hrex_res.n_windows == 3
        dg, pair_dgs = free_energy(hrex_res, temperature=300.0)
        assert np.isfinite(dg)
        assert pair_dgs.shape == (2,)

    # 4. WorkerPool (parallel windows + HREX over WorkerPool)
    with create_worker_pool(cfg, n_workers=3, backend=backend_name) as pool:
        assert len(pool) == 3
        assert pool.backend == backend_name
        pool_results = pool.run_all(steps=10)
        assert len(pool_results) == 3
        assert all(r.n_frames in (1, 2) for r in pool_results)

        with Engine(cfg, backend=backend_name) as prep_eng:
            starts = prepare(prep_eng, even_windows(3), steps=5)
        pool_hrex = hrex(pool, starts, cycles=2, block=10, energy=5, seed=11)
        assert pool_hrex.cycles == 2
        assert pool_hrex.n_windows == 3


def test_rust_metal_cpu_process_latch_and_secondary_conformance(
    workdir_fixture: Path,
) -> None:
    """When both 'metal' and 'rust-cpu' are installed on macOS:
    1. Verify switching between them in the same process raises BackendUnavailableError.
    2. Run the full conformance suite for the secondary Rust backend in a clean subprocess.
    """
    if os.environ.get("Q_ENGINE_CONFORMANCE_BACKENDS"):
        return
    avail = available_backends()
    if not ("metal" in avail and "rust-cpu" in avail):
        return

    cfg = Config.from_inp(
        workdir_fixture / "benzene.inp",
        steps=5,
        energy=5,
        energy_file="",
        final_file="",
    )
    # In-process tests already latched "metal"; requesting "rust-cpu" must raise cleanly.
    with pytest.raises(BackendUnavailableError, match="latched"):
        Engine(cfg, backend="rust-cpu")

    # Run full conformance suite for "rust-cpu" in an isolated subprocess
    env = dict(os.environ)
    env["Q_ENGINE_CONFORMANCE_BACKENDS"] = "rust-cpu"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            str(Path(__file__)),
            "-k",
            "not test_rust_metal_cpu_process_latch_and_secondary_conformance",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Secondary rust-cpu conformance subprocess failed:\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
