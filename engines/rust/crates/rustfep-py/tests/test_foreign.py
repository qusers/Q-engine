"""F6 of specifications/foreign-work-table.md: foreign works of nonlinear soft-core runs in
RunResult and the energy table (no .en or .fhe file), and rustfep.foreign_bar
against `rustfep bar`."""

import csv
import json
import shutil
import subprocess

import numpy as np
import pytest

import rustfep
from conftest import BIN, REFERENCE, run_cli

FIX = REFERENCE / "softcore-constraints"
WINDOWS = ("l000", "l025", "l050", "l075", "l100")


def setup(directory, case):
    directory.mkdir(parents=True, exist_ok=True)
    meta = json.loads((FIX / "cases.json").read_text())["cases"][case]
    shutil.copy(FIX / meta["topology"], directory / "system.top")
    for f in ("system.fep", "run.inp"):
        shutil.copy(FIX / case / f, directory / f)
    return directory / "run.inp"


def no_energy_files(directory):
    return not [p.name for p in directory.iterdir() if p.suffix in (".en", ".fhe")]


@pytest.fixture(scope="module")
def window(tmp_path_factory):
    """One window in Python and with the CLI (both fast mode)."""
    case = "gapsys_shake_l050"
    py, cli = tmp_path_factory.mktemp("py"), tmp_path_factory.mktemp("cli")
    engine = rustfep.Engine(setup(py, case))
    result = engine.run()
    setup(cli, case)
    run_cli(cli, args=("--run", "w"))
    return result, py, cli


def test_run_result_foreign_arrays(window):
    r, py, _ = window
    n, m = r.n_frames, 5
    assert r.foreign_lambdas.tolist() == [0.0, 0.25, 0.5, 0.75, 1.0]
    assert r.foreign_work.shape == (n, m) and r.n_targets == m
    assert np.all(r.foreign_work[:, 2] == 0.0)          # the source target
    assert no_energy_files(py), "Engine.run wrote a .en or .fhe file"


def test_table_columns_and_cli_table(window):
    r, _, cli = window
    cols = r.table_columns()
    assert cols[-14:] == (["softcore_method"] + [f"softcore_param_{k}" for k in range(1, 4)]
                          + [f"foreign_lambda_{k}" for k in range(1, 6)] + [f"W_{k}" for k in range(1, 6)])
    assert r.softcore_method == "gapsys" and len(r.softcore_parameters) == 3
    assert no_energy_files(cli), "rustfep qdyn wrote a .en or .fhe file"
    with open(cli / "energy_table.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert list(rows[0]) == cols
    work = np.array([[float(row[f"W_{k}"]) for k in range(1, 6)] for row in rows])
    assert np.array_equal(work, r.foreign_work)          # same mode and inputs: same bits
    recs = r.to_records("w")
    assert [rec["W_2"] for rec in recs] == r.foreign_work[:, 1].tolist()
    assert {row["softcore_method"] for row in rows} == {"gapsys"}
    assert [float(rows[0][f"softcore_param_{k}"]) for k in (1, 2, 3)] == list(r.softcore_parameters)
    assert rows[0]["run"] == "w" and rows[0]["part"] == "1"


def test_default_label_and_guard(tmp_path):
    """G3 through the CLI: label = energy file stem; a rerun is refused, then continued."""
    case = "gapsys_shake_l000"
    setup(tmp_path, case)
    run_cli(tmp_path)
    with open(tmp_path / "energy_table.csv", newline="") as fh:
        first = list(csv.DictReader(fh))
    assert {(row["run"], row["part"]) for row in first} == {("run", "1")}    # run.en
    p = subprocess.run([str(BIN), "qdyn", "run.inp"], cwd=tmp_path, capture_output=True, text=True)
    assert p.returncode != 0 and "--continue-run" in p.stderr
    run_cli(tmp_path, args=("--continue-run",))
    with open(tmp_path / "energy_table.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert [row["part"] for row in rows] == ["1"] * len(first) + ["2"] * len(first)


def test_linear_run_has_no_foreign_arrays(tmp_path):
    from conftest import case_text, set_value, setup_case
    text = set_value(case_text("vacuum_seed"), "steps", 20)
    r = rustfep.Engine(setup_case(tmp_path, "vacuum_seed", text)).run()
    assert r.foreign_lambdas is None and r.foreign_work is None and r.n_targets == 0
    assert r.softcore_method is None
    assert not any(c.startswith(("W_", "foreign_lambda_")) for c in r.table_columns())


def test_foreign_bar_equals_cli(tmp_path):
    table = tmp_path / "all.csv"
    for w in WINDOWS:
        d = tmp_path / w
        setup(d, f"gapsys_shake_{w}")
        run_cli(d, args=("--energy-table", str(table), "--run", w))
    got = rustfep.foreign_bar(table, temperature=298.0, skip=0)
    p = subprocess.run([str(BIN), "bar", str(table), "--skip", "0", "-o", str(tmp_path / "bar")],
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    want = json.loads((tmp_path / "bar.json").read_text())
    assert got == want
    assert got["windows"] == [0.0, 0.25, 0.5, 0.75, 1.0]
    assert got["runs"] == [[w] for w in WINDOWS]
    assert got["softcore_method"] == "gapsys" and len(got["softcore_parameters"]) == 3
    with pytest.raises(ValueError, match="no frames remain"):
        rustfep.foreign_bar(table)                       # default skip 100 > 9 frames
