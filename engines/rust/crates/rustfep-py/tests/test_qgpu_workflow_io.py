"""The workflow adapter must preserve the engine's output and state rules."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from rustfep import Config, InputError, qgpu_compat
from test_qgpu_surface import _write_synthetic_case


DEEP = Path("nested_" * 14)


def _config(directory, *, fep=False):
    _write_synthetic_case(directory)
    options = dict(fep="FEP1.fep", lambdas=(0.5, 0.5)) if fep else {}
    return Config(topology="dualtop.top", steps=4, stepsize=0.25, seed=7,
                  temperature=300., initial_temperature=300., energy=0,
                  constrain_solvent=False, _workdir=str(directory), **options)


@pytest.mark.parametrize("source, target", [(1., 0.64), (0.8, 1.), (1., 1.)])
def test_deferred_energy_cannot_bypass_foreign_table(tmp_path, source, target):
    cfg = _config(tmp_path, fep=True)
    name = DEEP / "window.en"
    with qgpu_compat.Engine(cfg) as eng:
        eng.update_config(energy=2, energy_file=name, rest_scale=source,
                          foreign_lambdas=(0.5, 0.7), foreign_rest=(source, target))
        if (source, target) == (1., 1.):
            res = eng.run()
        else:
            with pytest.warns(RuntimeWarning, match="REST2.*append_csv"):
                res = eng.run()
        assert res.foreign_work.shape == (1, 2)
        assert np.isfinite(res.foreign_work).all()
        assert np.isfinite(res.final_foreign_work).all()
        assert res.energy_file_bytes()
        assert not (tmp_path / name).exists()


def test_deferred_files_and_copy(tmp_path, monkeypatch):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    with qgpu_compat.Engine(_config(tmp_path)) as eng:
        name, final = DEEP / "run.en", DEEP / "run.re"
        eng.update_config(energy=2, energy_file=name, final_file=final)
        before = eng.input_text, eng.restart_bytes()
        with pytest.raises(InputError):
            eng.update_config(hmr_target_mass=-1, energy_file="", final_file="")
        assert before == (eng.input_text, eng.restart_bytes())
        with eng.copy() as replica:
            assert replica.restart_bytes() == before[1]
            assert not replica.config.restart
            res = replica.run()
            assert (tmp_path / name).read_bytes() == res.energy_file_bytes() != b""
            assert (tmp_path / final).read_bytes() == replica.restart_bytes() != before[1]
        assert before == (eng.input_text, eng.restart_bytes())
        eng.update_config(energy=0, energy_file=DEEP / "empty.en", final_file="")
        eng.run()
        assert not (tmp_path / DEEP / "empty.en").exists()
        eng.update_config(final_file=DEEP / "old.re")
        eng.set_input(eng.input_text)
        eng.update_config(final_file="", energy=2)
        eng.run()
        assert not (tmp_path / DEEP / "empty.en").exists()
        assert not (tmp_path / DEEP / "old.re").exists()
    assert not list(elsewhere.iterdir())


def test_config_equality_does_not_identify_loaded_topology(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    first = _config(a)
    second = replace(first, _workdir=str(b))
    assert first == second and first is not second
    top, _ = _write_synthetic_case(b)
    top.write_text(top.read_text().replace("3.5 1.5 0.0  4.5 1.5", "5.5 1.5 0.0  6.5 1.5"))
    worker = qgpu_compat.InProcessAsyncEngine
    with worker(first) as one, worker(first) as same, worker(second) as two:
        assert one.get_state()["coords"][2, 0] == 3.5
        assert same.get_state()["coords"][2, 0] == 3.5
        assert two.get_state()["coords"][2, 0] == 5.5
