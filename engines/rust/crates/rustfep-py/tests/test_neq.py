"""Work item 1 of docs/neq.md: NEQ ([lambda_scaling]) runs carry the switched lambda,
dU/dlambda and accumulated work per energy frame, in RunResult and in the energy table
(columns neq_lambda, neq_dUdl, neq_work; specifications/energy-table.md).

Uses the Na+-water sphere NEQ driver input of the sphere fixtures (Q main ebb00769,
scripts/reference/sphere_cases.py): 50 steps, energy every 5 steps, log every step.
"""

import csv
import json
import shutil

import numpy as np
import pytest

import rustfep
from conftest import REFERENCE, read, run_cli

SPHERE = REFERENCE / "sphere"
CASE = "na_water_neq_linear"            # lambdas (1, 0), linear schedule
NEQ_COLUMNS = ["neq_lambda", "neq_dUdl", "neq_work"]


def stage_case(directory):
    directory.mkdir(parents=True, exist_ok=True)
    shutil.copy(SPHERE / f"{CASE}.top", directory / "system.top")
    shutil.copy(SPHERE / f"{CASE}.fep", directory / "system.fep")
    meta = json.loads((SPHERE / f"{CASE}.json").read_text())
    for name in meta.get("files", []):
        shutil.copy(SPHERE / f"{CASE}.{name}", directory / name)
    inp = directory / "run.inp"
    inp.write_text((SPHERE / f"{CASE}_driver.inp").read_text())
    return inp


def work_lines(log):
    """{step: (work, dU/dlambda)} from the run log's NEQ lines, as printed (E24.16:
    16 significant digits)."""
    out = {}
    for line in log.splitlines():
        if not line.startswith("At step "):
            continue
        # "At step S, work accumulated was W and dU and dlambda were D DL"
        words = line.split()
        step = int(words[2].rstrip(","))
        out[step] = (float(words[6]), float(line.split("were", 1)[1].split()[0]))
    return out


@pytest.fixture(scope="module")
def neq_run(tmp_path_factory):
    if not (SPHERE / f"{CASE}_driver.inp").is_file():
        pytest.skip(f"sphere NEQ fixtures not found in {SPHERE}")
    d = tmp_path_factory.mktemp("neq")
    engine = rustfep.Engine(stage_case(d))
    return engine, engine.run(), d


def test_run_result_neq_arrays(neq_run):
    _, r, _ = neq_run
    n = r.n_frames
    assert n > 0
    for a in (r.neq_lambda, r.neq_dudl, r.neq_work_frames):
        assert a is not None and a.shape == (n,) and a.dtype == np.float64
    # Linear schedule from lambda_1 = 1: rustFEP's binary64 ratio step/nsteps
    # (docs/neq.md, repairs; Q's REAL ratio only with q_compat).
    want = 1.0 * (1.0 - r.steps.astype(np.float64) / float(r.n_steps))
    assert r.neq_lambda.tolist() == want.tolist()
    assert np.all(np.diff(r.neq_lambda) < 0)
    # The table's lambda columns stay the input lambdas.
    assert r.lambdas.tolist() == [1.0, 0.0]
    # Work and dU/dlambda of each frame: the log's NEQ line at that step.
    lines = work_lines(r.log)
    for f, step in enumerate(r.steps.tolist()):
        work, du = lines[step]
        assert abs(work - r.neq_work_frames[f]) <= 1e-15 * abs(r.neq_work_frames[f]), step
        assert abs(du - r.neq_dudl[f]) <= 1e-15 * abs(r.neq_dudl[f]), step
    assert r.neq_work is not None and r.neq_work == pytest.approx(lines[r.n_steps][0],
                                                                  rel=1e-15, abs=0)


def test_table_columns_and_cli_table(neq_run, tmp_path):
    _, r, _ = neq_run
    cols = r.table_columns()
    assert cols[-3:] == NEQ_COLUMNS
    assert cols == rustfep.table_columns(2, neq=True)
    assert rustfep.table_columns(2) == cols[:-3]
    path = tmp_path / "table.csv"
    r.append_csv(path, run="fwd")
    rows = list(csv.DictReader(path.open(newline="")))
    assert list(rows[0]) == cols
    assert [float(row["neq_work"]) for row in rows] == r.neq_work_frames.tolist()
    assert [float(row["neq_dUdl"]) for row in rows] == r.neq_dudl.tolist()
    assert [float(row["neq_lambda"]) for row in rows] == r.neq_lambda.tolist()
    recs = r.to_records("fwd")
    assert [rec["neq_work"] for rec in recs] == r.neq_work_frames.tolist()
    # The CLI writes the same table (same mode and inputs: same bits).
    cli = tmp_path / "cli"
    stage_case(cli)
    run_cli(cli, args=("--energy-table", "table.csv", "--run", "fwd"))
    assert read(cli / "table.csv") == read(path)


def test_neq_and_plain_runs_do_not_mix(neq_run, tmp_path):
    _, r, _ = neq_run
    plain_dir = tmp_path / "plain"
    # The same sphere case without [lambda_scaling]: plain MD.
    inp = stage_case(plain_dir)
    text = inp.read_text()
    assert text.count("[lambda_scaling]") == 1
    head, _, rest = text.partition("[lambda_scaling]")
    tail = rest[rest.find("\n["):] if "\n[" in rest else "\n"
    inp.write_text(head + tail.lstrip("\n"))
    engine = rustfep.Engine(inp)
    plain = engine.run()
    assert plain.neq_lambda is None and plain.neq_dudl is None
    assert plain.neq_work_frames is None and plain.neq_work is None
    assert not set(NEQ_COLUMNS) & set(plain.table_columns())
    path = tmp_path / "table.csv"
    r.append_csv(path, run="fwd")
    before = path.read_bytes()
    with pytest.raises(ValueError, match="header differs"):
        plain.append_csv(path, run="plain")
    assert path.read_bytes() == before
