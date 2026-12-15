"""P4, P5, P8, P10: energies in memory, qfep from memory, current-frame energies and
forces, the energy table."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest

import rustfep
from conftest import (REFERENCE, case_text, continuation, read, run_cli, run_qfep_cli, set_file,
                      set_lambdas, set_value, setup_case)

# The energy table's columns (specifications/energy-table.md), written out here
# independently of the package.
SYSTEM = ("p_Ubond p_Uangle p_Utor p_Uimp w_Ubond w_Uangle w_Utor w_Uimp qp_Ubond qp_Uangle "
          "qp_Utor qp_Uimp pp_Ucoul pp_Uvdw pw_Ucoul pw_Uvdw ww_Ucoul ww_Uvdw qx_Ucoul qx_Uvdw "
          "LRF Uradx Upolx Ushell Ufix Upres Urestr").split()
QTERMS = ("SUM Ubond Uangle Utor Uimp Ucoul Uvdw Urestr qq_Ucoul qq_Uvdw qp_Ucoul qp_Uvdw "
          "qw_Ucoul qw_Uvdw").split()
# the .en record field of each per-state column (RECORD_FIELDS order)
QFIELD = [1, 2, 3, 4, 5, 6, 7, 14, 8, 9, 10, 11, 12, 13]


def expected_columns(n):
    cols = ["run", "part", "step", "time_ps"] + [f"lambda_{k}" for k in range(1, n + 1)]
    cols += ["Utot", "Upot", "Ukin", "Temp", "Tfree", "Tfree_solute", "Tfree_solvent"] + SYSTEM
    for k in range(1, n + 1):
        cols += [f"{q}_{k}" for q in QTERMS]
    return cols


@pytest.fixture(scope="module")
def vacuum_run(tmp_path_factory):
    d = tmp_path_factory.mktemp("vac")
    text = set_value(case_text("vacuum_seed"), "steps", 400)
    engine = rustfep.Engine(setup_case(d, "vacuum_seed", text))
    return engine, engine.run(), d


def test_run_result_fields(vacuum_run):
    """P10: QGPU's RunResult names and shapes, plus the extras."""
    engine, r, _ = vacuum_run
    n, s = 400 // 5 - 1, 2          # energy every 5 steps, step > 0, steps 0..399
    assert r.steps.tolist() == list(range(5, 400, 5))
    assert r.lambdas.shape == (s,) and r.q_energy.shape == (n, s)
    for name in ("upot", "ukin", "utot", "temperature", "tfree", "tfree_solute", "tfree_solvent"):
        assert getattr(r, name).shape == (n,)
    assert r.final_q.shape == (s,)
    assert all(isinstance(getattr(r, k), float) for k in ("final_upot", "final_ukin", "final_utot"))
    assert r.q_terms.shape == (n, s, len(r.q_term_names)) and list(r.q_term_names) == QTERMS
    assert r.system_terms.shape == (n, len(SYSTEM)) and list(r.system_term_names) == SYSTEM
    assert np.array_equal(r.utot, r.upot + r.ukin)
    # QGPU: the potential at the run's lambdas is E_rest + lambdas @ q_energy
    assert r.n_steps == 400


def test_energies_equal_energy_file(vacuum_run):
    """P4: q_energy, lambdas and every q term equal the .en file, bit for bit."""
    _, r, d = vacuum_run
    data = read(d / "run.en")
    assert r.energy_file_bytes() == data
    rec = rustfep.read_energy_file(d / "run.en", 2)["records"]
    assert rec.shape == (r.n_frames, 2, 15)
    assert np.array_equal(rec[:, :, 0], np.broadcast_to(r.lambdas, (r.n_frames, 2)))
    assert np.array_equal(rec[:, :, 1], r.q_energy)
    for t, field in enumerate(QFIELD):
        assert np.array_equal(rec[:, :, field], r.q_terms[:, :, t]), QTERMS[t]


def test_energies_in_memory_without_file(tmp_path):
    """P4: with energy_file="" no file is written; the bytes equal the CLI's file."""
    text = set_value(case_text("vacuum_seed"), "steps", 100)
    setup_case(tmp_path / "cli", "vacuum_seed", text)
    run_cli(tmp_path / "cli")
    engine = rustfep.Engine(setup_case(tmp_path / "py", "vacuum_seed", text))
    engine.update_config(energy_file="", trajectory_file="", final_file="")
    r = engine.run()
    assert not (tmp_path / "py" / "run.en").exists()
    assert not (tmp_path / "py" / "final.re").exists()
    assert r.energy_file_bytes() == read(tmp_path / "cli" / "run.en")
    assert engine.restart_bytes() == read(tmp_path / "cli" / "final.re")


WINDOWS = ["benzene_fep_arithmetic_synthetic", "na_softcore_arithmetic_synthetic"]
TOPS = {"benzene_fep_arithmetic_synthetic": "benzene_arithmetic_synthetic.top",
        "na_softcore_arithmetic_synthetic": "na_benzene_arithmetic_synthetic.top"}


@pytest.mark.parametrize("name", WINDOWS)
def test_qfep_from_memory(tmp_path, name):
    """P5: qfep on in-memory window energies = `rustfep qfep` on the files = Q's report."""
    import shutil
    data = json.loads((REFERENCE / f"windows/{name}.json").read_text())
    template = data["input"]
    head = template[: template.index("[lambdas]")]
    qfep_inp = REFERENCE / f"windows/{name}.qfep.inp"
    cli = tmp_path / "cli"
    cli.mkdir()
    shutil.copy(REFERENCE / TOPS[name], cli / "system.top")
    shutil.copy(REFERENCE / f"fep/{name}.fep", cli / "system.fep")
    windows = data["windows"]

    def text_for(k, lambdas):
        lam = " ".join(f"{x:.3f}" for x in lambdas)
        return f"{head}[lambdas]\n{lam}\n".replace("run.en", f"{name}_w{k}.en")

    for k, lam in enumerate(windows):
        (cli / f"w{k}.inp").write_text(text_for(k, lam))
        run_cli(cli, f"w{k}.inp")
    want = run_qfep_cli(cli, qfep_inp)                       # Q dev: also energies.csv
    want_main = run_qfep_cli(cli, qfep_inp, "--no-energies-csv")

    # one engine, every window from the same start (as the fixture's runs), in memory
    py = tmp_path / "py"
    py.mkdir()
    shutil.copy(cli / "system.top", py / "system.top")
    shutil.copy(cli / "system.fep", py / "system.fep")
    engine = rustfep.Engine(text_for(0, windows[0]), workdir=py)
    start = engine.get_state()
    seed = engine.get_setting("MD", "random_seed")
    tmaxw = engine.get_setting("MD", "initial_temperature")
    energies = {}
    for k, lam in enumerate(windows):
        engine.set_state(start)
        engine.update_config(lambdas=lam, seed=int(seed), initial_temperature=float(tmaxw),
                             energy_file="", trajectory_file="", final_file="")
        energies[f"{name}_w{k}.en"] = engine.run()
    assert not list(py.glob("*.en"))
    ours = rustfep.qfep(qfep_inp, energies, workdir=py)
    assert ours == want
    assert read(py / "energies.csv") == read(cli / "energies.csv")
    main = rustfep.qfep(qfep_inp, energies, workdir=py, energies_csv=False)
    assert main == want_main
    q = (REFERENCE / f"windows/{name}.qfep.out").read_text()
    assert main.endswith(q[q.index("--> Number of energy files:"):])


def test_compute_equals_final_and_finite_differences(vacuum_run):
    """P8: compute() at the run's end = final_*; forces = -grad by central differences."""
    engine, r, _ = vacuum_run
    f = engine.compute()
    assert np.array_equal(f.q_energy, r.final_q)
    assert f.upot == r.final_upot
    assert np.array_equal(f.q_terms, r.final_q_terms)
    assert np.array_equal(f.system_terms, r.final_system_terms)
    assert f.forces.shape == (engine.n_atoms, 3)

    x0 = engine.positions
    h = 1e-5
    rng = np.random.default_rng(7)
    atoms = rng.choice(engine.n_atoms, size=min(10, engine.n_atoms), replace=False)
    try:
        for i in atoms:
            for c in range(3):
                e = []
                for sign in (1, -1):
                    x = x0.copy()
                    x[i, c] += sign * h
                    engine.positions = x
                    e.append(engine.compute().upot)
                fd = -(e[0] - e[1]) / (2 * h)
                assert abs(f.forces[i, c] - fd) <= 1e-5 + 1e-6 * abs(f.forces[i, c]), (i, c)
    finally:
        engine.positions = x0


def test_energy_table(vacuum_run, tmp_path):
    """P10: columns, header once, the .en frames only, exact reals, refusal of another
    header."""
    engine, r, d = vacuum_run
    path = tmp_path / "energies.csv"
    r.append_csv(path, run="w0")
    r.append_csv(path, run="w1")
    lines = path.read_text().splitlines()
    assert lines[0].split(",") == expected_columns(2) == r.table_columns()
    assert sum(line.startswith("run,") for line in lines) == 1
    rows = list(csv.DictReader(path.open()))
    assert len(rows) == 2 * r.n_frames                   # no final-state row
    first = rows[: r.n_frames]
    assert [int(x["step"]) for x in first] == r.steps.tolist()
    rec = rustfep.read_energy_file(d / "run.en", 2)["records"]
    for f, row in enumerate(first):
        assert row["run"] == "w0"
        assert float(row["time_ps"]) == r.time_ps[f] == r.steps[f] * r.stepsize / 1000.0
        assert float(row["Utot"]) == r.utot[f] and float(row["Temp"]) == r.temperature[f]
        assert float(row["Upot"]) == r.upot[f] and float(row["Ukin"]) == r.ukin[f]
        for k in range(2):
            assert float(row[f"lambda_{k + 1}"]) == r.lambdas[k]
            for t, q in enumerate(QTERMS):
                assert float(row[f"{q}_{k + 1}"]) == r.q_terms[f, k, t] == rec[f, k, QFIELD[t]]
        for t, s in enumerate(SYSTEM):
            assert float(row[s]) == r.system_terms[f, t]
    assert r.to_records("w0") == [
        {c: (v if c == "run" else int(v) if c in ("part", "step") else float(v))
         for c, v in row.items()}
        for row in first]

    other = tmp_path / "other.csv"
    other.write_text("run,step,foo\n")
    with pytest.raises(ValueError):
        r.append_csv(other, run="x")
    assert other.read_text() == "run,step,foo\n"

    # G3: a label already in the table: refused, next part, or replaced.
    before = path.read_bytes()
    with pytest.raises(ValueError, match="already in the table"):
        r.append_csv(path, run="w0")
    assert path.read_bytes() == before
    r.append_csv(path, run="w0", if_exists="continue")
    assert path.read_text().splitlines()[-1].startswith("w0,2,")
    r.append_csv(path, run="w0", if_exists="replace")
    labels = [(row["run"], row["part"]) for row in csv.DictReader(path.open())]
    assert labels == [("w1", "1")] * r.n_frames + [("w0", "1")] * r.n_frames


def test_energy_table_equals_cli(tmp_path):
    """P10: the same two runs through `rustfep qdyn --energy-table` and through
    RunResult.append_csv give byte-identical tables."""
    text = set_value(case_text("vacuum_seed"), "steps", 200)
    follow = set_file(set_file(continuation(text, "final.re"), "energy", "run2.en"),
                      "final", "final2.re")
    follow = set_file(set_lambdas(set_value(follow, "steps", 100), (0.6, 0.4)),
                      "trajectory", "run2.dcd")
    cli = tmp_path / "cli"
    setup_case(cli, "vacuum_seed", text)
    (cli / "run2.inp").write_text(follow)
    run_cli(cli, "run.inp", args=["--energy-table", "table.csv"])          # label: run (run.en)
    run_cli(cli, "run2.inp", args=["--energy-table", "table.csv", "--run", "window 2"])

    py = tmp_path / "py"
    engine = rustfep.Engine(setup_case(py, "vacuum_seed", text))
    engine.run().append_csv(py / "table.csv", run="run")
    engine.update_config(steps=100, lambdas=(0.6, 0.4), energy_file="run2.en",
                         final_file="final2.re", trajectory_file="run2.dcd")
    engine.run().append_csv(py / "table.csv", run="window 2")
    assert read(py / "table.csv") == read(cli / "table.csv")
