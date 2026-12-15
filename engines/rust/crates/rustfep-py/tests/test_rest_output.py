"""REST2 energies, Hamiltonian labels and analysis guards (docs/qgpu-rest-output.md)."""

import csv
import json
import shutil
import subprocess

import numpy as np
import pytest

import rustfep
from conftest import BIN, REFERENCE, run_cli, set_lambdas, set_value, setup_case


def linear(directory):
    # The same Q ebb00769 window input as energy_file_oracle, shortened.
    data = json.loads((REFERENCE / "windows/benzene_fep_arithmetic_synthetic.json").read_text())
    text = set_value(set_lambdas(data["input"], [0.6, 0.4]), "steps", 12)
    return rustfep.Engine(setup_case(directory, "vacuum_seed", text))


def check_weighted(lambdas, q, system):
    # Per-state bonded terms and Q-X must reconstruct the system columns.
    for i, j in zip((1, 2, 3, 4, 5, 6), (8, 9, 10, 11, 18, 19)):
        np.testing.assert_allclose(q[..., i] @ lambdas, system[..., j], rtol=1e-12, atol=1e-12)


def test_scaled_linear_cli_and_in_memory_agree(tmp_path):
    engine = linear(tmp_path / "py")
    engine.update_config(rest_scale=0.64, foreign_lambdas=(0.4, 0.7), foreign_rest=(0.64, 0.49))
    cli = tmp_path / "cli"
    setup_case(cli, "vacuum_seed", engine.input_text)
    log = run_cli(cli, args=("--run", "w"))
    assert "Linear FEP:" in log and "Nonlinear soft-core:" not in log
    with pytest.warns(RuntimeWarning, match="REST2.*append_csv"):
        result = engine.run()
    assert result.has_rest and result.rest_scale == 0.64
    assert result.foreign_rest.tolist() == [0.64, 0.49]
    assert np.all(result.foreign_work[:, 0] == 0.0)
    assert result.n_frames == 2
    check_weighted(result.lambdas, result.q_terms, result.system_terms)
    check_weighted(result.lambdas, result.final_q_terms, result.final_system_terms)
    q = rustfep.read_energy_file(result.energy_file_bytes(), 2)["records"]
    assert np.array_equal(q[:, :, 1], result.q_energy)
    assert np.array_equal(q[:, :, 8:14], result.q_terms[:, :, 8:14])
    for directory in (cli, engine.workdir):
        assert not list(directory.glob("*.en")) and not list(directory.glob("*.fhe"))

    table = tmp_path / "windows.csv"
    result.append_csv(table, "w")
    assert table.read_bytes() == (cli / "energy_table.csv").read_bytes()
    assert result.table_columns() == rustfep.table_columns(2, 2, rest=True)
    with table.open() as f:
        records = list(csv.DictReader(f))
    assert list(records[0]) == result.table_columns()
    for i, record in enumerate(result.to_records("w")):
        assert record["rest_scale"] == 0.64
        assert record["softcore_method"] == "none"
        for k in (1, 2):
            assert record[f"foreign_rest_{k}"] == result.foreign_rest[k - 1]
            assert record[f"rest_W_{k}"] == result.foreign_work[i, k - 1]
            assert f"W_{k}" not in record

    with pytest.raises(ValueError, match="REST2"):
        rustfep.foreign_bar(table, skip=0)
    bar = subprocess.run([str(BIN), "bar", str(table), "--skip", "0"], cwd=tmp_path,
                         capture_output=True, text=True)
    assert bar.returncode != 0 and "REST2" in bar.stderr
    with pytest.raises(rustfep.QfepError, match="REST2"):
        rustfep.qfep("1\n", {"w.en": result}, workdir=tmp_path)
    with pytest.raises(ValueError, match="REST2"):
        result.write_energy_file(tmp_path / "w.en")
    assert not (tmp_path / "w.en").exists()


def test_final_only_scaled_target(tmp_path):
    engine = linear(tmp_path)
    engine.update_config(steps=1, foreign_lambdas=(0.4, 0.7), foreign_rest=(1.0, 0.64),
                         energy_file="", final_file="")
    result = engine.run()
    assert result.has_rest and result.rest_scale == 1.0
    assert result.foreign_rest.tolist() == [1.0, 0.64]
    assert result.n_frames == 0 and result.n_targets == 2
    assert result.foreign_work.shape == (0, 2)
    assert "rest_W_2" in result.table_columns()
    frame = engine.compute()
    assert np.array_equal(frame.foreign_rest, result.foreign_rest)
    assert np.array_equal(frame.q_energy, result.final_q)
    assert np.array_equal(frame.foreign_work, result.final_foreign_work)
    target = engine.copy()
    target.update_config(rest_scale=0.64, lambdas=(0.3, 0.7), foreign_lambdas=())
    assert abs(target.compute().upot - frame.upot - frame.foreign_work[1]) < 1e-8


def test_source_only_rest_and_unit_scale_compatibility(tmp_path):
    engine = linear(tmp_path)
    plain = engine.copy().run()
    engine.update_config(rest_scale=1.0)
    unit = engine.copy().run()
    assert not plain.has_rest and not unit.has_rest
    assert plain.energy_file_bytes() == unit.energy_file_bytes() == (tmp_path / "run.en").read_bytes()
    assert unit.table_columns() == plain.table_columns() == rustfep.table_columns(2)
    assert "rest_scale" not in unit.table_columns()
    engine.update_config(lambdas=(1.0, 0.0), rest_scale=0.81, energy_file="scaled.en")
    with pytest.warns(RuntimeWarning, match="REST2"):
        scaled = engine.run()
    assert not (tmp_path / "scaled.en").exists()
    assert scaled.has_rest and scaled.foreign_rest is None
    assert scaled.table_columns() == rustfep.table_columns(2, rest=True)
    assert scaled.to_records("w")[0]["rest_scale"] == 0.81
    assert "\t".join(["0.000000"] * 9) in scaled.log.splitlines()  # inactive log state
    assert np.any(scaled.q_energy[:, 1] != 0.0)                  # not zeroed in records


def test_unit_scale_linear_foreign_bar(tmp_path):
    engine = linear(tmp_path)
    table = tmp_path / "linear.csv"
    for b in (0.0, 1.0):
        window = engine.copy()
        window.update_config(lambdas=(1.0 - b, b), foreign_lambdas=(0.0, 1.0),
                             foreign_rest=(1.0, 1.0), final_file="")
        result = window.run()
        assert not result.has_rest and result.foreign_rest.tolist() == [1.0, 1.0]
        assert result.table_columns()[-2:] == ["W_1", "W_2"]
        assert "Linear FEP:" in result.log and "Nonlinear soft-core:" not in result.log
        result.append_csv(table, f"w{b}")
    analysis = rustfep.foreign_bar(table, skip=0)
    assert analysis["windows"] == [0.0, 1.0] and analysis["softcore_method"] == "none"
    assert np.isfinite(analysis["total_delta_g_kcal"])


def test_nonlinear_state_components_use_source_not_target_scale(tmp_path):
    ref = REFERENCE / "softcore"
    driver = "drv_gapsys_arithmetic_correction"
    shutil.copy(ref / "na_benzene_water_arithmetic.top", tmp_path / "system.top")
    shutil.copy(ref / f"{driver}.fep", tmp_path / "system.fep")
    engine = rustfep.Engine((ref / f"{driver}.inp").read_text(), workdir=tmp_path)
    raw = engine.compute()
    engine.update_config(rest_scale=0.64, energy_file="", final_file="")
    scaled = engine.compute()
    assert scaled.rest_scale == 0.64 and scaled.foreign_rest.tolist() == [1.0] * 5
    assert np.any(raw.q_terms[:, 12:14] != 0.0), "test needs Q-water interactions"
    for cols, factor in [([1, 2, 4, 7], 1.0), ([3, 8, 9], 0.64), ([10, 11, 12, 13], 0.8)]:
        np.testing.assert_allclose(scaled.q_terms[:, cols], raw.q_terms[:, cols] * factor,
                                   rtol=1e-12, atol=1e-12)
    check_weighted(scaled.lambdas, scaled.q_terms, scaled.system_terms)
    # Equal state-2 weight, different scale: this is not self work.
    assert abs(scaled.foreign_work[2] - (raw.upot - scaled.upot)) < 1e-8
    assert abs(scaled.foreign_work[2]) > 1e-5


def test_engine_copy_properties_and_pure_rest_hrex(tmp_path):
    engine = linear(tmp_path)
    clone = engine.copy()
    assert clone.precision == "double"
    assert clone.config.temperature == engine.config.temperature

    # Properties delegate to the native parser (inline comments & Fortran D exponents).
    text = engine.input_text
    text = text.replace("temperature               300.0", "temperature               3.0D2 ! K")
    text += "\n[foreign_lambdas]\n0.4 ! target 1\n4.0D-1 ! target 2\n[foreign_rest]\n1.0 ! hot\n6.4D-1 ! cold\n"
    engine.set_input(text)
    assert engine.temperature == 300.0
    assert engine.rest_scale == 1.0
    assert engine.foreign_lambdas.tolist() == [0.4, 0.4]
    assert engine.foreign_rest.tolist() == [1.0, 0.64]

    # HREX prepare() on a fresh Engine with initial_temperature draws Maxwell velocities.
    fresh = linear(tmp_path / "fresh")
    assert fresh.config.initial_temperature is not None and fresh.config.initial_temperature > 0.0
    starts = rustfep.hrex.prepare(fresh, [(0.6, 0.4), (0.6, 0.4)], steps=2, scales=[1.0, 0.64])
    assert all(np.linalg.norm(s.state["velocities"]) > 0.0 for s in starts)

    # Pure-REST2 HREX (same lambdas, distinct scales) runs end-to-end on a real Engine.
    res = rustfep.hrex.hrex(fresh, starts, cycles=2, block=2, energy=1, seed=7)
    assert res.foreign_work[0].shape == (4, 2)
    assert res.scales == [1.0, 0.64]
    assert res.target_scales == [(1.0, 0.64), (1.0, 0.64)]

    # Non-2-state windows are rejected cleanly.
    with pytest.raises(ValueError, match="two-state"):
        rustfep.hrex.prepare(fresh, [(1.0,), (0.5,)], steps=1)
    with pytest.raises(ValueError, match="two-state"):
        rustfep.hrex.hrex(
            fresh,
            [rustfep.hrex.Start((1.0,), starts[0].state), rustfep.hrex.Start((0.5,), starts[1].state)],
            cycles=1,
            block=1,
            energy=1,
        )
