"""R3 on an actual Gapsys Hamiltonian, with the Q ebb00769 fixture."""

from dataclasses import replace
import shutil
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import REFERENCE
import rustfep
from rustfep import hrex


def _engine(directory):
    ref = REFERENCE / "softcore"
    name = "drv_gapsys_arithmetic_correction"
    shutil.copy(ref / "na_benzene_water_arithmetic.top", directory / "system.top")
    shutil.copy(ref / f"{name}.fep", directory / "system.fep")
    return rustfep.Engine((ref / f"{name}.inp").read_text(), workdir=directory)


@pytest.mark.parametrize("energy", [2, 4])
def test_gapsys_replicas(tmp_path, energy):
    engine = _engine(tmp_path)
    # A fresh midpoint must be the same seeded run, not a drift from
    # zero velocities supplied back to the engine by prepare().
    midpoint = engine.copy()
    midpoint.update_config(steps=4, lambdas=(0.5, 0.5), rest_scale=0.8,
                           energy=0, energy_file="", trajectory_file="", final_file="",
                           foreign_lambdas=())
    midpoint.run()
    starts = hrex.prepare(engine, hrex.even_windows(3), steps=4, scales=[1.0, 0.8, 1.0])
    for key in ("coords", "velocities"):
        np.testing.assert_array_equal(starts[1].state[key], midpoint.get_state()[key])
    assert np.any(starts[1].state["velocities"])
    result = hrex.hrex(engine, starts, cycles=4, block=4, energy=energy, seed=7)
    assert result.tried.tolist() == [2, 2]
    for k, work in enumerate(result.foreign_work):
        assert work.shape == (16 // energy, len(result.targets[k]))
        assert result.q_energy[k].shape == (16 // energy, 2)
        assert np.isfinite(work).all()
        assert np.max(np.abs(work[:, result.target_indices[k].index(k)])) < 1e-8
    dg, pairs = hrex.free_energy(result, 300.0)
    assert len(pairs) == 2 and np.isfinite(dg)
    with pytest.warns(RuntimeWarning, match="scaled endpoints"):
        hrex.free_energy(replace(result, scales=[0.6, 0.8, 1.0]), 300.0)
    assert {p.name for p in tmp_path.iterdir()} == {"system.top", "system.fep"}


def test_invalid_hrex_ladders_do_not_change_engine(tmp_path):
    engine = _engine(tmp_path)
    state = engine.get_state()
    before = engine.input_text, engine.restart_bytes()
    windows = [hrex.Start(w, state) for w in hrex.even_windows(3)]
    for bad in (replace(windows[0], scale=1.0), replace(windows[2], scale=np.nan),
                replace(windows[2], lambdas=(1.0 - 5e-13, 5e-13)),
                replace(windows[2], lambdas=(np.nan, 0.0)),
                replace(windows[2], lambdas=(1.0,)),
                replace(windows[2], lambdas=(0.2, 0.9))):
        with pytest.raises(ValueError):
            hrex.hrex(engine, [*windows[:2], bad], cycles=2, block=4, energy=4)
        assert before == (engine.input_text, engine.restart_bytes())


def test_incomplete_or_nonfinite_work():
    result = SimpleNamespace(final_q=[0.0, 0.0], q_energy=[], foreign_work=[],
                             final_foreign_work=np.zeros(2))
    with pytest.raises(ValueError, match="incomplete"):
        hrex._block_samples(result, 2, 2)
    result.final_foreign_work[0] = np.nan
    with pytest.raises(ValueError, match="final"):
        hrex._block_samples(result, 1, 2)
