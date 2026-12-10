"""Fixture-free Python tests for G3 (S2) and G6 (A2) of docs/qgpu-features.md.

Self-contained: builds synthetic Q topologies and FEP files in a temporary directory
and needs no reference fixtures. Runs either under pytest or directly with:
    python -B crates/rustfep-py/tests/test_qgpu_parity.py
"""

from dataclasses import replace
from pathlib import Path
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
    SeqRestraint,
    WallRestraint,
)


def _synthetic_topology_text():
    """Minimal 4-atom, 2-molecule Q topology (version 5.06, arithmetic LJ, sphere)."""
    zeros_100 = "0" * 100
    # Exclude bonded pairs (1,2) and (3,4): atom 0 bit 0 = 1, atom 2 bit 0 = 1.
    ex_100 = ("1" + "0" * 24) + ("0" * 25) + ("1" + "0" * 24) + ("0" * 25)
    return "\n".join([
        "Q topology file",
        "TITLE    synthetic audit system",
        "VERSION  5.06",
        "FF_TYPE  1",
        "END",
        "4 4",
        "0.0 0.0 0.0  1.2 0.0 0.0  3.0 1.5 0.0  4.2 1.5 0.0",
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


def _shake_fep_text():
    return "\n".join([
        "[FEP]",
        "states 2",
        "",
        "[atoms]",
        "1 1",
        "2 2",
        "",
        "[shake_constraints]",
        "1 2 1.0 1.6",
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


def _base_inp(extra_md="", fep="sys.fep", lambdas="0.75 0.25", extra_sections=""):
    lines = [
        "[MD]",
        "steps                     10",
        "stepsize                  1.0",
        "temperature               300.0",
        "bath_coupling             10.0",
        "random_seed               7",
        "initial_temperature       300.0",
    ]
    if extra_md:
        lines.append(extra_md)
    lines.extend([
        "",
        "[intervals]",
        "output                    5",
        "energy                    5",
        "non_bond                  5",
        "",
        "[files]",
        "topology                  sys.top",
        "energy                    run.en",
        "final                     final.re",
    ])
    if fep:
        lines.append(f"fep                       {fep}")
    if lambdas:
        lines.extend(["", "[lambdas]", lambdas])
    if extra_sections:
        lines.extend(["", extra_sections])
    return "\n".join(lines) + "\n"


def _bond_length(coords, i, j):
    return float(np.linalg.norm(coords[i] - coords[j]))


def test_g3_s2_fep_shake_rebuilt_on_update_config_lambdas(tmp_path):
    """S2: Engine.update_config(lambdas=...) rebuilds FEP [shake_constraints] lengths
    for both Q main (SHAKE) and Q dev (LINCS)."""
    (tmp_path / "sys.top").write_text(_synthetic_topology_text())
    (tmp_path / "sys.fep").write_text(_shake_fep_text())

    for label, extra_md in (
        ("shake", "shake_solvent             off\nshake_solute              on"),
        ("lincs", "constrain_solvent         off\nconstrain_solute          on"),
    ):
        inp = tmp_path / f"run_{label}.inp"
        inp.write_text(_base_inp(extra_md=extra_md, lambdas="0.75 0.25"))
        eng = Engine(inp)
        eng.update_config(energy_file="", final_file="")

        eng.run(steps=5)
        d1 = _bond_length(eng.positions, 0, 1)
        expected1 = 0.75 * 1.0 + 0.25 * 1.6  # 1.15 A
        assert abs(d1 - expected1) < 1e-3, f"{label}: got {d1}, expected {expected1}"

        # Change lambda between runs: target moves from 1.15 A to 1.45 A.
        eng.update_config(lambdas=(0.25, 0.75))
        # Seed a small valid kick or run straight on; constraint target must update to 1.45 A.
        eng.run(steps=5)
        d2 = _bond_length(eng.positions, 0, 1)
        expected2 = 0.25 * 1.0 + 0.75 * 1.6  # 1.45 A
        assert abs(d2 - expected2) < 1e-3, f"{label}: got {d2}, expected {expected2}"


def test_g6_exception_hierarchy_and_typed_errors(tmp_path):
    """A2: QgpuError / InputError / ConstraintError / CudaError hierarchy and raising."""
    assert issubclass(QgpuError, RuntimeError)
    assert issubclass(InputError, QgpuError)
    assert issubclass(InputError, ValueError)
    assert issubclass(ConstraintError, QgpuError)
    assert issubclass(CudaError, QgpuError)
    assert issubclass(rustfep.QfepError, QgpuError)

    # Unsupported precision raises InputError.
    (tmp_path / "sys.top").write_text(_synthetic_topology_text())
    inp = tmp_path / "run.inp"
    inp.write_text(_base_inp(
        extra_md="constraint_algorithm      SHAKE SHAKE\nconstrain_solvent         off\nconstrain_solute          on",
        fep="",
        lambdas="",
    ))
    try:
        Engine(inp, precision="spfp")
    except InputError:
        pass
    else:
        raise AssertionError("precision='spfp' must raise InputError")

    # Missing file raises InputError.
    try:
        Config.from_inp(tmp_path / "does_not_exist.inp")
    except InputError:
        pass
    else:
        raise AssertionError("missing .inp must raise InputError")

    # Wrong state shape raises InputError (which is also ValueError).
    eng = Engine(inp)
    eng.update_config(energy_file="", final_file="")
    try:
        eng.set_state({"coords": np.zeros((2, 3))})
    except InputError as e:
        assert isinstance(e, ValueError)
    else:
        raise AssertionError("wrong coords shape must raise InputError")

    # Empty theta_corr is accepted on a 0-shell system (QGPU compatibility).
    s = eng.get_state()
    eng.set_state({"coords": s["coords"], "velocities": s["velocities"], "theta_corr": []})

    # Constraint failure raises ConstraintError and leaves engine state unchanged.
    good_state = eng.get_state()
    bad_coords = good_state["coords"].copy()
    bad_coords[1] = bad_coords[0]  # zero bond vector -> strict SHAKE fails immediately
    eng.set_state({"coords": bad_coords})
    before = eng.get_state()["coords"].copy()
    try:
        eng.run(steps=2)
    except ConstraintError as e:
        assert isinstance(e, QgpuError)
    else:
        raise AssertionError("impossible SHAKE constraint must raise ConstraintError")
    assert np.array_equal(eng.get_state()["coords"], before)

    # Recoverable after restoring a valid state.
    eng.set_state(good_state)
    res = eng.run(steps=2)
    assert res.n_steps == 2


def test_g6_config_from_inp_direct_and_restraints(tmp_path):
    """A2: Config, Config.from_inp, Engine(config), restraint types, and update_config keys."""
    top = tmp_path / "sys.top"
    fep = tmp_path / "sys.fep"
    top.write_text(_synthetic_topology_text())
    fep.write_text(_shake_fep_text())

    inp = tmp_path / "run.inp"
    inp.write_text(_base_inp(
        extra_md="shake_solvent             off\nshake_solute              off",
        lambdas="0.5 0.5",
    ))

    # Config.from_inp resolves paths and applies overrides.
    cfg = Config.from_inp(inp, steps=4, energy_file="", final_file="")
    assert Path(cfg.topology) == top.resolve()
    assert Path(cfg.fep) == fep.resolve()
    assert cfg.steps == 4
    assert cfg.lambdas == (0.5, 0.5)
    assert cfg.energy_file == ""
    assert cfg.final_file == ""
    assert "topology" in FIXED and "steps" not in FIXED

    # Engine(config) works, respects precision and in-memory output flags.
    eng = Engine(cfg, device=0, precision="double")
    assert eng.precision == "double"
    assert eng.config.steps == 4
    assert eng.config.energy_file == ""

    # Restraint dataclasses and new QGPU update_config keys.
    pos_r = PosRestraint(1, 0, (0.0, 0.0, 0.0), Coord(5.0, 5.0, 5.0))
    dist_r = DistRestraint(1, 3, 2.5, 4.0, 10.0, 0)
    seq_r = SeqRestraint(1, 2, 2.0, True, 0)
    ang_r = AngRestraint(1, 2, 3, 0, 120.0, 5.0)
    wall_r = WallRestraint(3, 4, 10.0, 1.0, 1.0, 1.0, False)

    eng.update_config(
        separate_scaling=True,
        shell_force=15.0,
        constrain_solute=False,
        constrain_hydrogens=False,
        trajectory_atoms="1 2",
        pos_restraints=[pos_r],
        dist_restraints=[dist_r],
        seq_restraints=[seq_r],
        ang_restraints=[ang_r],
        wall_restraints=[wall_r],
    )
    snap = eng.config
    assert snap.separate_scaling is True
    assert abs(snap.shell_force - 15.0) < 1e-12
    assert snap.pos_restraints == (pos_r,)
    assert snap.dist_restraints == (dist_r,)
    assert snap.seq_restraints == (seq_r,)
    assert snap.ang_restraints == (ang_r,)
    assert snap.wall_restraints == (wall_r,)

    # Run with all restraints active, and verify no files written when files == "".
    res = eng.run()
    assert res.n_steps == 4
    assert not (tmp_path / "run.en").exists()
    assert not (tmp_path / "final.re").exists()

    # Passing both constrain_solute and shake_solute in one call raises InputError.
    try:
        eng.update_config(constrain_solute=True, shake_solute=False)
    except InputError:
        pass
    else:
        raise AssertionError("mixing constrain_solute and shake_solute must raise InputError")

    # Direct Config(...) construction fills defaults from the Rust parser.
    direct = Config(
        topology=str(top),
        fep=str(fep),
        steps=3,
        stepsize=1.0,
        temperature=300.0,
        initial_temperature=300.0,
        seed=11,
        constrain_solvent=False,
    )
    assert direct.bath_coupling == 10.0
    assert direct.non_bond == 10
    assert direct.output == 10
    assert direct.lambdas == (1.0,)  # FEP without [lambdas] -> single state at 1.0
    assert direct.solute_constraint_algorithm == "lincs"
    assert direct.solvent_constraint_algorithm == "settle"

    # Restart round-trip via load_restart (03daf0a4).
    re_path = tmp_path / "saved.re"
    eng.write_restart(re_path)
    saved = eng.get_state()
    eng.set_state({"coords": saved["coords"] + 1.0})
    eng.load_restart(re_path)
    assert np.array_equal(eng.get_state()["coords"], saved["coords"])
    assert np.array_equal(eng.get_state()["velocities"], saved["velocities"])
    try:
        eng.load_restart(tmp_path / "missing.re")
    except InputError:
        pass
    else:
        raise AssertionError("load_restart on missing file must raise InputError")


def test_g6_run_result_foreign_lambdas_and_final_foreign_work(tmp_path):
    """A2: RunResult.foreign_lambdas, foreign_work and final_foreign_work on Gapsys soft-core."""
    top = tmp_path / "sys.top"
    fep = tmp_path / "sys.fep"
    top.write_text(_synthetic_topology_text())
    fep.write_text(_gapsys_fep_text())

    cfg = Config(
        topology=str(top),
        fep=str(fep),
        steps=10,
        stepsize=1.0,
        temperature=300.0,
        initial_temperature=300.0,
        seed=13,
        constrain_solvent=False,
        constrain_solute=False,
        constrain_hydrogens=False,
        energy=5,
        lambdas=(0.5, 0.5),
        foreign_lambdas=(0.0, 0.5, 1.0),
    )
    eng = Engine(cfg)
    r = eng.run()

    assert r.foreign_lambdas is not None
    assert r.foreign_work is not None
    assert r.final_foreign_work is not None
    assert r.foreign_lambdas.tolist() == [0.0, 0.5, 1.0]
    assert r.foreign_work.shape == (r.n_frames, 3) and r.n_frames == 1
    assert r.final_foreign_work.shape == (3,)
    assert r.n_targets == 3
    assert r.softcore_method == "gapsys"
    assert len(r.softcore_parameters) == 3
    # Source target (0.5) work is identically zero.
    assert np.all(r.foreign_work[:, 1] == 0.0)
    assert r.final_foreign_work[1] == 0.0

    # Verify final_foreign_work matches direct H(target) - H(source) at the final coordinates.
    u_src = eng.compute().upot
    for idx, t in enumerate((0.0, 0.5, 1.0)):
        eng.update_config(lambdas=(1.0 - t, t), foreign_lambdas=(t,))
        u_tgt = eng.compute().upot
        assert abs(r.final_foreign_work[idx] - (u_tgt - u_src)) < 1e-10, (
            f"target {t}: final_foreign_work={r.final_foreign_work[idx]}, "
            f"direct={u_tgt - u_src}"
        )

    # Also check n_frames == 0 (steps < energy) still populates foreign_lambdas & final_foreign_work.
    eng.update_config(lambdas=(0.5, 0.5), foreign_lambdas=(0.0, 0.5, 1.0), energy=10)
    r0 = eng.run(steps=3)
    assert r0.n_frames == 0
    assert r0.foreign_lambdas.tolist() == [0.0, 0.5, 1.0]
    assert r0.foreign_work.shape == (0, 3)
    assert r0.final_foreign_work.shape == (3,)
    assert r0.final_foreign_work[1] == 0.0

    # Linear run without [foreign_lambdas] keeps None (backward-compatible with F6).
    cfg_lin = replace(
        Config(
            topology=str(top),
            steps=4,
            stepsize=1.0,
            temperature=300.0,
            initial_temperature=300.0,
            seed=13,
            constrain_solvent=False,
        ),
        steps=4,
    )
    r_lin = Engine(cfg_lin).run()
    assert r_lin.foreign_lambdas is None
    assert r_lin.foreign_work is None
    assert r_lin.final_foreign_work is None
    assert r_lin.n_targets == 0


def test_g6_long_paths_relative_to_workdir_and_80_char_limit(tmp_path):
    """Config/Engine write `[files]` paths relative to workdir (avoiding Q's 80-char truncation)
    and raise a clear InputError naming the 80-character limit when a path cannot fit."""
    long_dir = tmp_path / ("very_long_directory_name_" * 4)
    long_dir.mkdir(parents=True)
    top = long_dir / "sys.top"
    fep = long_dir / "sys.fep"
    top.write_text(_synthetic_topology_text())
    fep.write_text(_shake_fep_text())
    assert len(str(top.resolve())) > 80

    inp = long_dir / "run.inp"
    inp.write_text(_base_inp(
        extra_md="shake_solvent             off\nshake_solute              off",
        lambdas="0.5 0.5",
    ))

    # 1. Config.from_inp keeps resolved absolute paths on Config, but Engine writes relative paths.
    cfg = Config.from_inp(inp, steps=2, energy_file="", final_file="")
    assert Path(cfg.topology) == top.resolve()
    assert Path(cfg.fep) == fep.resolve()
    eng = Engine(cfg)
    assert eng.get_setting("files", "topology") == "sys.top"
    assert eng.get_setting("files", "fep") == "sys.fep"
    assert eng.run().n_steps == 2

    # 2. Direct Config(...) with long absolute paths under the same folder.
    direct = Config(
        topology=str(top),
        fep=str(fep),
        steps=2,
        stepsize=1.0,
        temperature=300.0,
        initial_temperature=300.0,
        seed=9,
        constrain_solvent=False,
        constrain_solute=False,
        lambdas=(0.5, 0.5),
    )
    eng2 = Engine(direct)
    assert eng2.get_setting("files", "topology") == "sys.top"
    assert eng2.get_setting("files", "fep") == "sys.fep"
    assert eng2.run().n_steps == 2

    # 3. update_config with absolute output paths under workdir writes relative paths.
    sub = long_dir / "sub"
    sub.mkdir()
    eng2.update_config(energy=5, energy_file=str(long_dir / "out.en"), final_file=sub / "out.re")
    assert eng2.get_setting("files", "energy") == "out.en"
    assert eng2.get_setting("files", "final") == "sub/out.re"

    # 4. Un-shortenable filename (> 80 chars) raises InputError naming the 80-character limit.
    too_long_name = long_dir / ("a" * 85 + ".top")
    try:
        Config(
            topology=str(too_long_name),
            steps=2,
            stepsize=1.0,
            temperature=300.0,
            initial_temperature=300.0,
            seed=9,
            constrain_solvent=False,
        )
    except InputError as e:
        assert "80" in str(e), f"error should mention 80-character limit: {e}"
    else:
        raise AssertionError("topology filename > 80 chars must raise InputError")

    # 5. Distant workdir where even relpath > 80 chars raises InputError naming the 80-char limit.
    far_dir = tmp_path / ("far_workdir_segment_" * 5)
    far_dir.mkdir()
    try:
        Engine(direct, workdir=far_dir)
    except InputError as e:
        assert "80" in str(e), f"error should mention 80-character limit: {e}"
    else:
        raise AssertionError("un-shortenable topology path > 80 chars must raise InputError")

    # 6. update_config with an un-shortenable > 80-char output filename raises InputError.
    try:
        eng2.update_config(energy_file=str(long_dir / ("e" * 85 + ".en")))
    except InputError as e:
        assert "80" in str(e), f"error should mention 80-character limit: {e}"
    else:
        raise AssertionError("energy_file > 80 chars must raise InputError")


def main():
    tests = [
        test_g3_s2_fep_shake_rebuilt_on_update_config_lambdas,
        test_g6_exception_hierarchy_and_typed_errors,
        test_g6_config_from_inp_direct_and_restraints,
        test_g6_run_result_foreign_lambdas_and_final_foreign_work,
        test_g6_long_paths_relative_to_workdir_and_80_char_limit,
    ]
    for fn in tests:
        with tempfile.TemporaryDirectory() as td:
            fn(Path(td))
        print(f"PASS {fn.__name__}")
    print(f"All {len(tests)} tests passed.")


if __name__ == "__main__":
    main()
