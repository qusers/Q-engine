"""Python Engine tests for hydrogen mass repartitioning (item G2 of docs/qgpu-features.md).

Self-contained (in-memory CH4 + 1 TIP3P water topology written to tmp_path):
- update_config(hmr=..., hmr_target_mass=...) updates the input and rebuilds masses per run;
- updating hmr_target_mass cleanly replaces an existing hmr-target-mass hyphen spelling;
- invalid HMR settings raise ValueError without mutating the engine;
- N0: hmr=False equals an input without hmr bit for bit and logs nothing about HMR.
"""

import os

import numpy as np
import pytest

import rustfep

METHANE_WATER_TOP = """\
Q topology file
TITLE     methane-water-hmr
DATE      2026-12-09
VERSION   5.01
FF_TYPE   1
END
8 5 Total no. of atoms, no. of solute atoms
0.0000 0.0000 0.0000
0.6293 0.6293 0.6293
0.6293 -0.6293 -0.6293
-0.6293 0.6293 -0.6293
-0.6293 -0.6293 0.6293
5.0000 0.0000 0.0000
5.75695 0.58588 0.0000
4.24305 0.58588 0.0000
8 No. of integer atom codes
1 2 2 2 2 3 4 4
7 4 No. of bonds, no. of solute bonds
1 2 1  1 3 1  1 4 1  1 5 1
7 8 3  6 7 2  6 8 2
3 No. of bond codes
1 680.0 1.0900 C-H
2 900.0 0.9572 O-H
3 900.0 1.5139 H-H
1 0 No. of angles, no. of solute angles
7 6 8 1
1 No. of angle codes
1 110.0 104.52
0 0 No. of torsions, no. of solute torsions
0 No. of torsion codes
0 0 No. of impropers, no. of solute impropers
0 1 No. of improper codes, imp_type
8 No. of atomic charges
0.0 0.0 0.0 0.0 0.0 -0.834 0.417 0.417
2 1 1 No. of charge groups, solute, use_switch_atom
5 1
1 2 3 4 5
3 6
6 7 8
4 No. of atom types
2 vdW combination rule
0.5 332.0 Electrostatic 1-4 scaling factor, Coulomb constant
Masses:
12.011 1.008 15.9994 1.008
R* normal:
1.908 1.487 1.7683 0.0
epsilon normal:
0.1094 0.0157 0.1521 0.0
R* polar:
1.908 1.487 1.7683 0.0
epsilon polar:
0.1094 0.0157 0.1521 0.0
R* 1-4:
1.908 1.487 1.7683 0.0
epsilon 1-4:
0.0547 0.00785 0.07605 0.0
0 No. of type-2 vdW interactions
0 No. of 1-4 neighbours
00000000000000000000000000000000000000000000000000000000000000000000000000000000
000000000000000000000000000000000000000000000
0 No. of long 1-4 neighbours
10 No. of excluded neighbours
11110000000000000000000001110000000000000000000000110000000000000000000000010000
000000000000000000000000000000000000000000000
0 No. of long exclusions
2 1 No. of residues, solute residues
1 6
Residue names:
CH4  HOH
2 No. of molecules
1 6
Atom type names:
C        HC       OW       HW
SYBYL types:
C.3   H     O.3   H
0 Solvent type (SPC)
20.0 20.0 Exclusion radius, solvent radius
0.0 0.0 0.0 Solute centre
0.0 0.0 0.0 Solvent centre
0 0 No. of excluded atoms, excluded waters
FFFFFFFF
"""


def _write_case(tmp_path, extra_md=""):
    (tmp_path / "system.top").write_text(METHANE_WATER_TOP)
    inp = f"""\
[MD]
steps                     10
stepsize                  2.0
temperature               300.0
bath_coupling             100.0
random_seed               42
initial_temperature       300.0
shake_solvent             on
shake_hydrogens           on
{extra_md}
[cut-offs]
solute_solute             10.0
solvent_solvent           10.0
solute_solvent            10.0

[sphere]
shell_radius              0.85
shell_force               10.0

[solvent]
polarization              off

[intervals]
non_bond                  5
output                    5
energy                    2

[files]
topology                  system.top
final                     final.re
energy                    run.en
"""
    p = tmp_path / "run.inp"
    p.write_text(inp)
    return p


def _strip_timing(log: str) -> str:
    return "\n".join(line for line in log.splitlines() if not line.startswith("MD loop:"))


def test_hmr_update_config_and_log(tmp_path):
    inp = _write_case(tmp_path, "hmr                       off\nhmr-target-mass           3.024\n")
    eng = rustfep.Engine(inp)
    eng.update_config(
        hmr=True,
        hmr_target_mass=2.5,
        stepsize=4.0,
        energy_file="",
        trajectory_file="",
        final_file="",
    )
    assert eng.get_setting("MD", "hmr") == "on"
    assert eng.get_setting("MD", "hmr_target_mass") == "2.5"
    assert eng.get_setting("MD", "hmr-target-mass") is None

    res = eng.run()
    assert res.n_steps == 10
    assert (
        "HMR enabled! Target hydrogen mass: 2.500 amu. "
        "Repartitioned solute hydrogens: 4. Heavy atoms kept heavier: 0"
    ) in res.log
    assert np.all(np.isfinite(res.tfree))


def test_hmr_invalid_target_leaves_engine_unchanged(tmp_path):
    inp = _write_case(tmp_path)
    eng = rustfep.Engine(inp)
    before = eng.input_text
    with pytest.raises(ValueError, match="non-positive mass"):
        eng.update_config(hmr=True, hmr_target_mass=5.0)
    assert eng.input_text == before

    with pytest.raises(ValueError, match="must be finite and > 0"):
        eng.update_config(hmr=True, hmr_target_mass=-1.0)
    assert eng.input_text == before


def test_hmr_selected_backend(tmp_path):
    """Also run this case alone with the Metal extension and RUSTFEP_METAL=1."""
    inp = _write_case(tmp_path, "hmr                       off\n")
    eng = rustfep.Engine(inp)
    before = eng.input_text, eng.restart_bytes()
    text = eng.input_text.replace("hmr                       off", "hmr                       on")
    assert text != before[0]
    changes = (lambda: eng.update_config(hmr=True), lambda: eng.set_input(text))
    for change in changes:
        if os.environ.get("RUSTFEP_METAL", "0") not in ("", "0"):
            with pytest.raises(ValueError, match="Metal.*HMR"):
                change()
            assert before == (eng.input_text, eng.restart_bytes())
        else:
            change()
            assert eng.get_setting("MD", "hmr") == "on"
            assert eng.restart_bytes() == before[1]
            eng.update_config(hmr=False)


def test_hmr_off_n0_matches_no_hmr_key(tmp_path):
    dir_a = tmp_path / "plain"
    dir_b = tmp_path / "off"
    dir_a.mkdir()
    dir_b.mkdir()
    eng_a = rustfep.Engine(_write_case(dir_a))
    eng_b = rustfep.Engine(_write_case(dir_b, "hmr                       off\n"))
    for eng in (eng_a, eng_b):
        eng.update_config(energy_file="", trajectory_file="", final_file="")

    res_a = eng_a.run()
    res_b = eng_b.run()
    assert "HMR" not in res_a.log
    assert "HMR" not in res_b.log
    assert _strip_timing(res_a.log) == _strip_timing(res_b.log)
    assert np.array_equal(res_a.upot, res_b.upot)
    assert np.array_equal(res_a.ukin, res_b.ukin)
    assert np.array_equal(res_a.tfree, res_b.tfree)
    state_a, state_b = eng_a.get_state(), eng_b.get_state()
    assert np.array_equal(state_a["coords"], state_b["coords"])
    assert np.array_equal(state_a["velocities"], state_b["velocities"])


def test_inspect_system_reports_hmr_and_lincs(tmp_path):
    (tmp_path / "system.top").write_text(METHANE_WATER_TOP)
    inp = tmp_path / "lincs.inp"
    inp.write_text(
        """\
[MD]
steps                     5
stepsize                  4.0
temperature               300.0
bath_coupling             100.0
random_seed               42
initial_temperature       300.0
constrain_solvent         on
constrain_hydrogens       on
constraint_algorithm      LINCS SETTLE
hmr                       on

[cut-offs]
solute_solute             10.0
solvent_solvent           10.0
solute_solvent            10.0

[sphere]
shell_radius              0.85
shell_force               10.0

[solvent]
polarization              off

[intervals]
non_bond                  5
output                    5
energy                    2

[files]
topology                  system.top
final                     final.re
energy                    run.en
"""
    )
    eng = rustfep.Engine(inp)
    info = eng.inspect_system()
    assert info["n_atoms"] == 8
    assert info["n_solute"] == 5
    assert info["hmr_report"] == {
        "target_mass": 3.024,
        "repartitioned_hydrogens": 4,
        "kept_heavier": [],
    }
    assert np.isclose(info["raw_masses"][0], 12.011)
    assert np.isclose(info["masses"][0], 3.947)
    assert np.allclose(info["masses"][1:5], 3.024)
    assert len(info["lincs_constraints"]) == 4
    assert [(i, j) for i, j, _ in info["lincs_constraints"]] == [(1, 2), (1, 3), (1, 4), (1, 5)]
    assert info["settle_constraints"] == 3
    assert info["shake_constraints"] == []

    eng.update_config(hmr=False)
    info_off = eng.inspect_system()
    assert info_off["hmr_report"] is None
    assert np.allclose(info_off["masses"], info_off["raw_masses"])
