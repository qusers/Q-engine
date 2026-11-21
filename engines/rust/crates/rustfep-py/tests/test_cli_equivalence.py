"""P2, P3, P6, P7: in-memory runs equal `rustfep qdyn` from files, byte for byte."""

import numpy as np
import pytest

import rustfep
from conftest import (assert_same_files, case_text, continuation, read, run_cli, set_file,
                      set_lambdas, set_value, setup_case)

SINGLE = [
    ("vacuum_seed", ["run.en", "run.dcd", "final.re"]),
    ("vacuum_restart", ["run.en", "run.dcd", "final.re"]),
    ("pbc_npt", ["run.en", "final.re"]),
    pytest.param("thrombin_seed", ["run.en", "run.dcd", "final.re"], marks=pytest.mark.slow),
]


@pytest.mark.parametrize("case,files", SINGLE)
def test_single_run_matches_cli(tmp_path, case, files):
    """P2: one run() writes the files `rustfep qdyn` writes."""
    setup_case(tmp_path / "cli", case)
    log = run_cli(tmp_path / "cli")
    engine = rustfep.Engine(setup_case(tmp_path / "py", case))
    result = engine.run()
    assert_same_files(tmp_path / "cli", tmp_path / "py", files)
    ours = "".join(line + "\n" for line in result.log.splitlines()
                   if not line.startswith("MD loop:"))
    assert ours == log, "run log differs"


# case -> (steps of the three runs, lambdas of runs 2 and 3, outputs)
CHAINS = {
    "vacuum_seed": ((300, 200, 100), ((0.6, 0.4), (0.7, 0.3)), True),
    "pbc_npt": ((20, 15, 10), ((0.6, 0.4), (0.7, 0.3)), False),
    "thrombin_seed": ((20, 10, 10), ((0.6, 0.4), (0.7, 0.3)), True),
}


def chain_inputs(case):
    """The three inputs of a chain of qdyn runs passing restart files."""
    steps, (l2, l3), trajectory = CHAINS[case]
    base = set_value(case_text(case), "steps", steps[0])
    texts = [base]
    for k, (n, lam) in enumerate(((steps[1], l2), (steps[2], l3)), start=2):
        t = continuation(base, f"final{k - 1}.re" if k > 2 else "final.re")
        t = set_value(t, "steps", n)
        t = set_lambdas(t, lam)
        t = set_file(t, "energy", f"run{k}.en")
        t = set_file(t, "final", f"final{k}.re")
        if trajectory:
            t = set_file(t, "trajectory", f"run{k}.dcd")
        texts.append(t)
    return texts


@pytest.mark.parametrize("case", ["vacuum_seed", "pbc_npt",
                                  pytest.param("thrombin_seed", marks=pytest.mark.slow)])
def test_continuation_matches_cli_chain(tmp_path, case):
    """P3: three run() calls with lambda and step changes = three chained qdyn runs."""
    steps, (l2, l3), trajectory = CHAINS[case]
    texts = chain_inputs(case)
    cli = tmp_path / "cli"
    setup_case(cli, case)
    for k, text in enumerate(texts, start=1):
        (cli / f"run{k}.inp").write_text(text)
        run_cli(cli, f"run{k}.inp")

    py = tmp_path / "py"
    engine = rustfep.Engine(setup_case(py, case, texts[0]))
    results = [engine.run()]
    for k, (n, lam) in enumerate(((steps[1], l2), (steps[2], l3)), start=2):
        files = {"energy_file": f"run{k}.en", "final_file": f"final{k}.re"}
        if trajectory:
            files["trajectory_file"] = f"run{k}.dcd"
        engine.update_config(steps=n, lambdas=lam, **files)
        results.append(engine.run())

    names = ["run.en", "final.re", "run2.en", "final2.re", "run3.en", "final3.re"]
    if trajectory:
        names += ["run.dcd", "run2.dcd", "run3.dcd"]
    assert_same_files(cli, py, names)
    for k, r in enumerate(results, start=1):
        en = "run.en" if k == 1 else f"run{k}.en"
        assert r.energy_file_bytes() == read(cli / en)
    if case == "pbc_npt":
        # the box moved (MC volume) and was carried from run to run
        assert engine.box is not None


def test_state_from_restart_file(tmp_path):
    """P7: set_state with a restart file's arrays, then run() = qdyn from that file."""
    restart = read(setup_case(tmp_path / "cli", "vacuum_restart").parent / "restart.re")
    run_cli(tmp_path / "cli")
    # an engine started from the topology (vacuum_seed input), given the state by hand
    engine = rustfep.Engine(setup_case(tmp_path / "py", "vacuum_seed"))
    n = engine.n_atoms
    x = np.frombuffer(restart[8:8 + 24 * n], "<f8").reshape(n, 3)
    v = np.frombuffer(restart[8 + 24 * n + 8 + 4:8 + 24 * n + 8 + 4 + 24 * n], "<f8").reshape(n, 3)
    engine.positions = x
    engine.velocities = v
    assert np.array_equal(engine.positions, x) and np.array_equal(engine.velocities, v)
    engine.set_input(case_text("vacuum_restart"))
    engine.run()
    assert_same_files(tmp_path / "cli", tmp_path / "py", ["run.en", "run.dcd", "final.re"])


def test_state_round_trip_and_errors(tmp_path):
    """P7: getters/setters round-trip exactly; bad shapes raise and change nothing."""
    engine = rustfep.Engine(setup_case(tmp_path, "vacuum_restart"))
    s = engine.get_state()
    rng = np.random.default_rng(1)
    x = s["coords"] + rng.normal(scale=1e-3, size=s["coords"].shape)
    engine.positions = x
    assert np.array_equal(engine.positions, x)
    before = engine.restart_bytes()
    with pytest.raises(ValueError):
        engine.positions = x[:-1]
    with pytest.raises(ValueError):
        engine.velocities = np.zeros((engine.n_atoms, 2))
    with pytest.raises(ValueError):
        engine.box = (np.ones(3), np.zeros(3))      # a sphere system has no box
    assert engine.restart_bytes() == before
    assert engine.box is None


def test_restart_write_and_load(tmp_path):
    """P6: write_restart = the run's restart file; runs from it = qdyn from it."""
    cli = tmp_path / "cli"
    setup_case(cli, "vacuum_seed", set_value(case_text("vacuum_seed"), "steps", 200))
    run_cli(cli)
    follow = set_value(continuation(case_text("vacuum_seed"), "final.re"), "steps", 100)
    follow = set_file(set_file(follow, "energy", "run2.en"), "final", "final2.re")
    follow = set_file(follow, "trajectory", "run2.dcd")
    (cli / "run2.inp").write_text(follow)
    run_cli(cli, "run2.inp")

    py = tmp_path / "py"
    engine = rustfep.Engine(setup_case(py, "vacuum_seed",
                                       set_value(case_text("vacuum_seed"), "steps", 200)))
    engine.run()
    assert engine.write_restart("written.re").read_bytes() == read(cli / "final.re")

    # a new engine from that restart file (read once), and load_restart on another engine
    (py / "run2.inp").write_text(follow)
    fresh = rustfep.Engine(py / "run2.inp")
    fresh.run()
    assert_same_files(cli, py, ["run2.en", "run2.dcd", "final2.re"])
    other = rustfep.Engine(py / "run2.inp")
    other.positions = other.positions + 0.01
    other.load_restart("final.re")
    assert other.restart_bytes() == read(cli / "final.re")
    other.update_config(energy_file="run2b.en", final_file="final2b.re", trajectory_file="")
    other.run()
    assert read(py / "run2b.en") == read(cli / "run2.en")
    assert read(py / "final2b.re") == read(cli / "final2.re")
