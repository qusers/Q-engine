"""State and configuration contracts from docs/qgpu-api-checks.md."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from rustfep import Config, Engine, InputError
from test_qgpu_parity import _base_inp, _synthetic_topology_text


def _case(directory, md="", sections=""):
    (directory / "sys.top").write_text(_synthetic_topology_text())
    inp = directory / "run.inp"
    inp.write_text(_base_inp(extra_md=md, fep="", lambdas="", extra_sections=sections))
    return inp


@pytest.mark.parametrize("source", ["load_restart", "set_state", "zero_velocities"])
def test_explicit_velocities_override_pending_draw(tmp_path, source):
    inp = _case(tmp_path)
    cfg = Config.from_inp(inp, energy_file="", final_file="")
    start = Engine(cfg)
    start.run(steps=3)
    if source == "zero_velocities":
        start.velocities = np.zeros_like(start.velocities)
    saved = start.write_restart("saved.re")
    control = Engine(replace(cfg, restart=saved, initial_temperature=None, seed=None))
    eng = Engine(cfg)
    if source == "load_restart":
        eng.load_restart("saved.re")
    else:
        eng.set_state(start.get_state())
    assert eng.config.initial_temperature is None
    assert eng.config.seed == 0
    assert eng.runs == 0
    expected = control.run(steps=1)
    actual = eng.run(steps=1)
    assert eng.restart_bytes() == control.restart_bytes()
    assert actual.final_ukin == expected.final_ukin
    assert actual.final_upot == expected.final_upot


def test_reseed_is_explicit_and_snapshot_is_not_stale_file(tmp_path):
    cfg = Config.from_inp(_case(tmp_path), energy_file="", final_file="")
    engine = Engine(cfg)
    engine.positions = engine.positions.copy()
    assert engine.config.seed == 7
    engine.write_restart("rustfep_state.re")
    engine.run(steps=2)
    snapshot = engine.config
    assert not snapshot.restart and not snapshot.final_file
    with pytest.raises(InputError, match="in-memory"):
        Engine(snapshot)
    engine.set_input(engine.input_text)
    assert not engine.config.restart
    engine.update_config(energy_file="", final_file="")
    before = (engine.input_text, engine.restart_bytes())
    with pytest.raises(InputError, match="initial_temperature"):
        engine.update_config(seed=99)
    assert before == (engine.input_text, engine.restart_bytes())
    state = engine.get_state()
    velocities = []
    for seed in (99, 101):
        engine.set_state(state)
        engine.update_config(seed=seed, initial_temperature=300.0)
        engine.run(steps=1)
        velocities.append(engine.velocities)
    assert not np.array_equal(*velocities)


@pytest.mark.parametrize("md, pair, dev", [
    ("shake_solvent off", ("shake", "shake"), False),
    ("constraint_rules main\nshake_solvent off", ("shake", "shake"), False),
    ("constraint_rules dev\nshake_solvent off", ("shake", "shake"), True),
    ("constrain_solvent off", ("lincs", "settle"), True),
])
def test_switches_do_not_change_constraint_solver(tmp_path, md, pair, dev):
    inp = _case(tmp_path, md)
    for initial in (inp, Config.from_inp(inp, constrain_solvent=True)):
        engine = Engine(initial)
        for settings in (dict(constrain_solvent=True), dict(shake_solute=True)):
            engine.update_config(**settings)
            cfg = engine.config
            assert cfg._dev_constraints == dev
            assert (cfg.solute_constraint_algorithm, cfg.solvent_constraint_algorithm) == pair
        assert cfg.constrain_solvent and cfg.constrain_solute


def test_direct_config_defaults_and_switches(tmp_path):
    args = dict(topology=tmp_path / "sys.top", steps=2, stepsize=1, temperature=300,
                seed=1, initial_temperature=300)
    cfg = Config(**args)
    assert cfg == Config(**args, constrain_solvent=True)
    assert cfg.solute_constraint_algorithm == "lincs"
    assert cfg.solvent_constraint_algorithm == "settle"
    assert not Config(**args, constrain_solvent="off").constrain_solvent
    with pytest.raises(InputError):
        Config(**args, constrain_solvent="sometimes")
    eng = Engine(_case(tmp_path, "hmr on\nhmr-target-mass 2.5"))
    assert eng.config.hmr and eng.config.hmr_target_mass == 2.5
    eng.update_config(hmr="off", hmr_target_mass=3.0, separate_scaling="off")
    assert not eng.config.hmr and eng.config.hmr_target_mass == 3.0
    assert not eng.config.separate_scaling


def test_disabled_mask_survives_roundtrip(tmp_path):
    inp = _case(tmp_path, sections="[trajectory_atoms]\n1 2 ! only the first molecule")
    eng = Engine(inp)
    assert eng.config.trajectory_atoms == "1 2"
    enabled = Config.from_inp(inp, trajectory=1, trajectory_file="only.dcd")
    assert enabled.trajectory_atoms == "1 2"
    mask = ["not excluded", "1 2"]
    eng.update_config(trajectory_atoms=mask)
    assert replace(eng.config, trajectory_atoms=mask).trajectory_atoms == "not excluded\n1 2"
    out = Engine(replace(eng.config, trajectory=1, trajectory_file="mask.dcd"))
    assert out.config.trajectory_atoms == "not excluded\n1 2"
    out.update_config(trajectory_file="")
    assert out.config.trajectory_file == ""
    out.run(steps=1)
    assert not (tmp_path / "mask.dcd").exists()
    for too_big in (["1 2"] * 21, "a" * 81):
        with pytest.raises(InputError, match="trajectory_atoms"):
            eng.update_config(trajectory_atoms=too_big)
        with pytest.raises(InputError, match="trajectory_atoms"):
            replace(eng.config, trajectory_atoms=too_big)


def test_water_and_comments_do_not_change_input_meaning(tmp_path):
    inp = _case(tmp_path, md="constraint_rules dev # newer defaults",
                sections="[water]\nradius 15\npolarization on")
    text = inp.read_text().replace("1.0\n", "1D0 ! timestep\n").replace(
        "energy                    5", "energy                    5 * every fifth")
    inp.write_text(text)
    cfg = Config.from_inp(inp)
    eng = Engine(cfg)
    assert eng.config == cfg
    assert "[solvent]" not in eng.input_text
    assert eng.get_setting("water", "radius") == "15"
    eng.update_config(steps=1)
    assert eng.config.energy == 5
    assert eng.stepsize == 1
    assert eng.config.solute_constraint_algorithm == "lincs"


def test_invalid_or_lossy_config_paths(tmp_path):
    inp = _case(tmp_path, sections=(
        "[distance_restraints]\n1:CA 2:CA 1 4 2 0\n1 2 1 4 2 0"
    ))
    with pytest.raises(InputError, match="named and numbered"):
        Config.from_inp(inp)
    assert "[distance_restraints]" not in Config.from_inp(inp, dist_restraints=())._to_inp_text()
    with pytest.raises(InputError, match="lambda"):
        Config.from_inp(inp, dist_restraints=(), fep="x.fep", lambdas=())
    long_top = tmp_path / ("shared" * 16) / "original.top"
    long_top.parent.mkdir()
    long_top.write_text(_synthetic_topology_text())
    link = tmp_path / "link.top"
    link.symlink_to(long_top)
    inp.write_text(_base_inp(fep="", lambdas="").replace("sys.top", "link.top"))
    cfg = Config.from_inp(inp)
    assert Path(cfg.topology) == link
    eng = Engine(cfg)
    assert eng.get_setting("files", "topology") == "link.top"
    for bad in ("sub dir/run.en", "a!b", "abc\nxyz"):
        with pytest.raises(InputError, match="ambiguous"):
            eng.update_config(energy_file=bad)
        with pytest.raises(InputError, match="ambiguous"):
            replace(cfg, topology=bad)


def test_rejected_updates_are_atomic(tmp_path):
    from test_qgpu_parity import _gapsys_fep_text

    (tmp_path / "sys.top").write_text(_synthetic_topology_text())
    (tmp_path / "sys.fep").write_text(_gapsys_fep_text())
    cfg = Config(topology=tmp_path / "sys.top", fep=tmp_path / "sys.fep",
                 steps=3, stepsize=1, initial_temperature=300, temperature=300, seed=7,
                 constrain_solvent=False, energy=1, lambdas=(0.5, 0.5),
                 foreign_lambdas=(0, 0.5, 1))
    eng = Engine(cfg)
    before = eng.input_text, eng.restart_bytes()
    for change in (dict(steps="not a number"), dict(seed=-10), dict(lambdas=(0.6, 0.6)),
                   dict(lambdas="0.5 0.5"), dict(foreign_lambdas="0")):
        with pytest.raises(InputError):
            eng.update_config(**change)
        assert before == (eng.input_text, eng.restart_bytes())
    with pytest.raises(InputError, match="box"):
        eng.set_state({"box": [1, 2, 3]})
    assert before == (eng.input_text, eng.restart_bytes())
    with pytest.raises(InputError, match="sequence"):
        replace(cfg, foreign_lambdas="0")
    eng.run()


def test_input_defaults_and_legacy_algorithm_case(tmp_path):
    inp = _case(tmp_path, "shake_solvent off")
    cfg = Config.from_inp(inp, polarisation=False, solute_constraint_algorithm="SHAKE",
                          solvent_constraint_algorithm="SHAKE", trajectory_file="traj.dcd",
                          trajectory=1)
    assert not cfg.polarisation and not cfg.charge_correction
    assert cfg.solute_constraint_algorithm == "shake" and not cfg._dev_constraints
    assert cfg.trajectory_atoms == "all"
    with pytest.raises(InputError, match="charge_correction"):
        replace(cfg, charge_correction=True)
    with pytest.raises(InputError, match="initial_temperature"):
        replace(cfg, restart="start.re", initial_temperature=None, seed=123)
    restart = Engine(inp).write_restart("start.re")
    cold = replace(cfg, restart=restart, initial_temperature=0.0)
    assert Engine(cold).config.initial_temperature == 0.0


def test_invalid_numbers_cannot_change_state_or_settings(tmp_path):
    cfg = Config.from_inp(_case(tmp_path), steps=500.0)
    assert cfg.steps == 500
    engine = Engine(cfg)
    before = engine.input_text, engine.restart_bytes()
    for change in (dict(steps=1.5), dict(seed=2**32 + 7), dict(energy=0.25),
                   dict(temperature=np.nan), dict(stepsize=np.inf)):
        with pytest.raises(InputError):
            replace(cfg, **change)
        with pytest.raises(InputError):
            engine.update_config(**change)
        assert before == (engine.input_text, engine.restart_bytes())
    for name in ("coords", "velocities", "theta_corr"):
        for bad in (np.nan, np.inf, "bad"):
            value = [bad] if name == "theta_corr" else np.full((engine.n_atoms, 3), bad)
            with pytest.raises(InputError):
                engine.set_state({name: value})
            assert before == (engine.input_text, engine.restart_bytes())


def test_fire_joint_projection_error():
    from rustfep.errors import ConstraintError, _wrap_runtime

    msg = "constraints sharing atoms did not converge together in FIRE"
    assert isinstance(_wrap_runtime(RuntimeError(msg)), ConstraintError)


@pytest.mark.parametrize("rules_key", ["constraint_rules", "constraint-rules"])
def test_m1_upgrade_constraint_rules_main_to_dev(tmp_path, rules_key):
    inp = _case(tmp_path)
    inp.write_text(inp.read_text().replace("[MD]\n", f"[MD]\n{rules_key} main\n", 1))
    cfg = Config.from_inp(inp)
    assert not cfg._dev_constraints and cfg.solute_constraint_algorithm == "shake"
    upgraded = replace(
        cfg, solute_constraint_algorithm="lincs", solvent_constraint_algorithm="settle"
    )
    assert upgraded.solute_constraint_algorithm == "lincs"
    assert upgraded.solvent_constraint_algorithm == "settle"
    rendered = upgraded._to_inp_text(workdir=tmp_path)
    assert "constraint-rules" not in rendered
    assert "constraint_rules" in rendered and "dev" in rendered
    eng = Engine(upgraded)
    assert eng.config.solute_constraint_algorithm == "lincs"
    eng.run(steps=1)


def test_m2_zero_initial_temperature_preserved_with_zero_seed(tmp_path):
    from rustfep import _inp

    inp = _case(tmp_path)
    restart = Engine(inp).write_restart("start.re")
    text = inp.read_text()
    text = _inp.set_key(text, "MD", "random_seed", "0")
    text = _inp.set_key(text, "MD", "initial_temperature", "0.0")
    text = _inp.set_key(text, "files", "restart", restart.name)
    zero_inp = tmp_path / "zero.inp"
    zero_inp.write_text(text)
    cfg = Config.from_inp(zero_inp)
    assert cfg.seed == 0
    assert cfg.initial_temperature == 0.0
    assert Engine(cfg).config.initial_temperature == 0.0

    omitted = tmp_path / "omitted.inp"
    omitted.write_text(_inp.set_key(text, "MD", "initial_temperature", None))
    cfg_none = Config.from_inp(omitted)
    assert cfg_none.initial_temperature is None


def test_m3_set_input_preserves_placeholder_nonwrite(tmp_path):
    inp = _case(tmp_path)
    cfg = Config.from_inp(
        inp, steps=2, energy=1, energy_file="", trajectory=0, trajectory_file="", final_file=""
    )
    eng = Engine(cfg)
    edited = eng.input_text.replace("steps                     2", "steps                     3")
    eng.set_input(edited)
    assert eng.config.final_file == ""
    assert eng.config.energy_file == ""
    assert eng.config.trajectory_file == ""
    res = eng.run()
    assert res.n_steps == 3 and res.n_frames == 2
    assert not (tmp_path / "rustfep_state.re").exists()
    assert not (tmp_path / "rustfep_memory.en").exists()
    assert not (tmp_path / "rustfep_memory.dcd").exists()


def test_m4_reject_bool_in_numeric_fields_and_vectors(tmp_path):
    cfg = Config.from_inp(_case(tmp_path), steps=2)
    eng = Engine(cfg)
    before = eng.input_text, eng.restart_bytes()
    for b in (True, False, np.bool_(True), np.bool_(False)):
        for bad_kw in (
            dict(steps=b),
            dict(seed=b),
            dict(energy=b),
            dict(temperature=b),
            dict(stepsize=b),
            dict(bath_coupling=b),
            dict(rest_scale=b),
        ):
            with pytest.raises(InputError):
                replace(cfg, **bad_kw)
            with pytest.raises(InputError):
                eng.update_config(**bad_kw)
            assert before == (eng.input_text, eng.restart_bytes())
        for vec_key in ("lambdas", "foreign_lambdas", "foreign_rest"):
            with pytest.raises(InputError):
                replace(cfg, **{vec_key: (b, 1.0)})
            with pytest.raises(InputError):
                eng.update_config(**{vec_key: (b, 1.0)})
            assert before == (eng.input_text, eng.restart_bytes())
