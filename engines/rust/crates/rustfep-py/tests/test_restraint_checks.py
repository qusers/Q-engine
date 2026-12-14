"""#42: typed restraint records and engine preflight (Q ebb00769, QGPU 03daf0a4)."""

from dataclasses import replace

import numpy as np
import pytest

from rustfep import (
    AngRestraint, Coord, DistRestraint, Engine, InputError, PosRestraint,
    SeqRestraint, WallRestraint,
)
from test_qgpu_parity import _base_inp, _shake_fep_text, _synthetic_topology_text


@pytest.fixture
def engine(tmp_path):
    (tmp_path / "sys.top").write_text(_synthetic_topology_text())
    (tmp_path / "sys.fep").write_text(_shake_fep_text())
    return Engine(_base_inp(), workdir=tmp_path)


@pytest.mark.parametrize("bad", [(), (5,), (5, 5), (1, 2, 3, 4), 5, "123"])
def test_position_requires_three_components_for_both_vectors(bad):
    with pytest.raises(InputError, match="3 numbers"):
        PosRestraint(1, 0, bad, Coord())
    with pytest.raises(InputError, match="3 numbers"):
        PosRestraint(1, 0, Coord(), bad)


@pytest.mark.parametrize("kind, args", [
    (SeqRestraint, (0, 4, 10)),
    (WallRestraint, (1, -1, 10, 2, 1, 1)),
    (PosRestraint, (False, 0, Coord(), Coord())),
    (DistRestraint, (1, 2.9, 0, 1, 2)),
    (AngRestraint, (1, 2, 0, 0, 90, 2)),
    (PosRestraint, (1, -1, Coord(), Coord())),
    (AngRestraint, (1, 2, 3, 0.1, 90, 2)),
    (DistRestraint, (1, 2, 0, 1, 2, -1)),
])
def test_indices_are_integers_not_coerced_or_clamped(kind, args):
    with pytest.raises(InputError):
        kind(*args)


@pytest.mark.parametrize("section", [
    "[sequence_restraints]\n0 4 10 1",
    "[atom_restraints]\n5 0 0 0 1 1 1 0",
    "[angle_restraints]\n1 2 3 90 2 -1",
    "[distance_restraints]\n2:0 1 0 2 1 0",
    "[wall_restraints]\n1 5 1 2 3 4 1",
])
def test_raw_input_checked_before_engine_construction_or_replacement(engine, section):
    text, forces = engine.input_text, engine.compute().forces
    bad = _base_inp(extra_sections=section)
    with pytest.raises(InputError, match="restraint"):
        Engine(bad, workdir=engine.workdir)
    with pytest.raises(InputError, match="restraint"):
        engine.set_input(bad)
    assert engine.input_text == text
    np.testing.assert_array_equal(engine.compute().forces, forces)


@pytest.mark.parametrize("key, row", [
    ("seq_restraints", SeqRestraint(1, 5, 10)),
    ("wall_restraints", WallRestraint(5, 5, 10, 2, 1, 1)),
    ("pos_restraints", PosRestraint(5, 0, Coord(), Coord(5))),
    ("pos_restraints", PosRestraint(1, 3, Coord(), Coord(5))),
    ("ang_restraints", AngRestraint(1, 2, 3, 3, 90, 2)),
    ("dist_restraints", DistRestraint(1, 2, 0, 1, 2, 3)),
])
def test_loaded_bounds_are_checked_before_accepting_typed_updates(engine, key, row):
    text, forces = engine.input_text, engine.compute().forces
    settings = {key: (row,)}
    with pytest.raises(InputError, match="restraint"):
        Engine(replace(engine.config, **settings))
    with pytest.raises(InputError, match="restraint"):
        engine.update_config(steps=99, **settings)
    assert engine.input_text == text
    np.testing.assert_array_equal(engine.compute().forces, forces)


XYZ = (-1.2345678901234567e-5, -2.3456789012345678e-5, -3.4567890123456789e-5)


def test_long_float64_position_and_wall_round_trip_exactly(engine):
    pos = PosRestraint(np.int64(1), 2, np.array(XYZ), (100.25,) * 3)
    wall = WallRestraint(2, 4, -XYZ[0], -XYZ[0], -XYZ[1], -XYZ[1], True)
    assert len(pos._inp_line()) <= 80 and len(wall._inp_line()) <= 80
    settings = dict(pos_restraints=(pos,), wall_restraints=(wall,))
    from_config = Engine(replace(engine.config, **settings))
    engine.update_config(**settings)
    for eng in (from_config, engine):
        assert eng.config.pos_restraints == (pos,)
        assert eng.config.wall_restraints == (wall,)
        # Atom 1 starts at the origin. Only the second state gets this energy.
        frame = eng.compute()
        restraint = frame.q_terms[:, frame.q_term_names.index("Urestr")]
        ex, ey, ez = (0.5 * 100.25 * (x * x) for x in XYZ)
        np.testing.assert_array_equal(restraint, [0.0, ex + ey + ez])


def test_two_digit_state_cannot_be_truncated_to_one(engine):
    x, k = (1.2345678901234567,) * 3, (10.125, 10.125, 5.125)
    original = " ".join(map(str, (1, *x, *k, 10)))
    assert len(original) == 81 and original[79:] == "10"
    row = PosRestraint(1, 10, x, k)
    with pytest.raises(InputError, match="ipsi 10"):
        engine.update_config(pos_restraints=[row])
    assert not engine.config.pos_restraints


@pytest.mark.parametrize("key, row", [
    ("pos_restraints", PosRestraint(1, 2, XYZ, tuple(-x for x in XYZ))),
    ("wall_restraints", WallRestraint(2, 4, -XYZ[0], -XYZ[1], -XYZ[0], -XYZ[1], True)),
])
def test_unrepresentable_records_fail_without_mutation(engine, key, row):
    settings = {key: (row,)}
    text, forces = engine.input_text, engine.compute().forces
    with pytest.raises(InputError, match="80-character"):
        replace(engine.config, **settings)
    with pytest.raises(InputError, match="80-character"):
        engine.update_config(**settings)
    assert engine.input_text == text
    np.testing.assert_array_equal(engine.compute().forces, forces)


def test_m4_restraint_field_validation():
    from rustfep import AngRestraint, Coord, DistRestraint, SeqRestraint

    # Valid bool and 0/1 int ih flags normalize to bool.
    assert SeqRestraint(1, 2, 10.0, ih=0, to_center=0).ih is False
    assert SeqRestraint(1, 2, 10.0, ih=1, to_center=1).ih is True
    assert WallRestraint(1, 2, 1.0, 10.0, 1.0, 2.0, ih=0).ih is False
    assert WallRestraint(1, 2, 1.0, 10.0, 1.0, 2.0, ih=1).ih is True

    # Invalid ih flags.
    for bad_ih in (2, -1, 1.0, "on", None):
        with pytest.raises(InputError):
            SeqRestraint(1, 2, 10.0, ih=bad_ih)
        with pytest.raises(InputError):
            WallRestraint(1, 2, 1.0, 10.0, 1.0, 2.0, ih=bad_ih)

    # Invalid to_center (bool, float, out of 32-bit int range, non-numeric).
    for bad_tc in (True, False, np.bool_(True), 1.5, 2**31, "bad"):
        with pytest.raises(InputError):
            SeqRestraint(1, 2, 10.0, ih=False, to_center=bad_tc)

    # Invalid float fields (bool, non-finite, non-numeric) rejected in __post_init__.
    for bad_f in (True, False, np.bool_(True), float("nan"), float("inf"), "bad"):
        with pytest.raises(InputError):
            Coord(bad_f, 0.0, 0.0)
        with pytest.raises(InputError):
            PosRestraint(1, 0, (bad_f, 0.0, 0.0), (1.0, 1.0, 1.0))
        with pytest.raises(InputError):
            PosRestraint(1, 0, (0.0, 0.0, 0.0), (1.0, bad_f, 1.0))
        with pytest.raises(InputError):
            SeqRestraint(1, 2, bad_f)
        with pytest.raises(InputError):
            DistRestraint(1, 2, bad_f, 2.0, 10.0)
        with pytest.raises(InputError):
            DistRestraint(1, 2, 1.0, bad_f, 10.0)
        with pytest.raises(InputError):
            DistRestraint(1, 2, 1.0, 2.0, bad_f)
        with pytest.raises(InputError):
            AngRestraint(1, 2, 3, 0, bad_f, 10.0)
        with pytest.raises(InputError):
            AngRestraint(1, 2, 3, 0, 109.5, bad_f)
        with pytest.raises(InputError):
            WallRestraint(1, 2, bad_f, 10.0, 1.0, 2.0)
        with pytest.raises(InputError):
            WallRestraint(1, 2, 1.0, bad_f, 1.0, 2.0)
        with pytest.raises(InputError):
            WallRestraint(1, 2, 1.0, 10.0, bad_f, 2.0)
        with pytest.raises(InputError):
            WallRestraint(1, 2, 1.0, 10.0, 1.0, bad_f)
