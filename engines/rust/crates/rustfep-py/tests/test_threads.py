"""P9: thread-count settings. Threads and the mode are process-wide, so each case runs
in a fresh Python process."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from conftest import case_text, read, run_cli, set_value, setup_case

SCRIPT = r"""
import hashlib, json, sys
from pathlib import Path
import rustfep
cfg = json.loads(sys.argv[1])
if cfg.get("threads"):
    rustfep.set_threads(cfg["threads"])
if "fast" in cfg:
    rustfep.set_fast(cfg["fast"])
e = rustfep.Engine(cfg["inp"])
e.run()
e.update_config(steps=60, lambdas=(0.6, 0.4), energy_file="run2.en", final_file="final2.re",
                trajectory_file="")
e.run()
d = Path(cfg["inp"]).parent
out = {f: hashlib.sha256((d / f).read_bytes()).hexdigest()
       for f in ("run.en", "final.re", "run2.en", "final2.re")}
out["threads"] = rustfep.threads()
out["fast"] = rustfep.fast()
print(json.dumps(out))
"""


def py(cfg, env):
    e = {k: v for k, v in os.environ.items() if k not in ("RUSTFEP_THREADS", "RUSTFEP_FAST")}
    e.update(env)
    p = subprocess.run([sys.executable, "-c", SCRIPT, json.dumps(cfg)], env=e,
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout)


def cli_hashes(d, env):
    text = set_value(case_text("pbc_npt"), "steps", 40)
    setup_case(d, "pbc_npt", text)
    run_cli(d, env=env)
    t2 = set_value(text, "steps", 60).replace("random_seed               112\n", "")
    t2 = t2.replace("initial_temperature       300.0\n", "")
    t2 = t2.replace("final                     final.re",
                    "final                     final2.re\nrestart                   final.re")
    t2 = t2.replace("energy                    run.en", "energy                    run2.en")
    t2 = t2.replace("[lambdas]\n0.500 0.500", "[lambdas]\n0.600 0.400")
    (d / "run2.inp").write_text(t2)
    run_cli(d, "run2.inp", env=env)
    return {f: hashlib.sha256(read(d / f)).hexdigest()
            for f in ("run.en", "final.re", "run2.en", "final2.re")}


@pytest.mark.parametrize("mode", ["fast", "exact"])
def test_thread_counts(tmp_path, mode):
    """Engine runs with RUSTFEP_THREADS=1, =4 and set_threads(4) equal the CLI's files at
    the same settings; in the fast mode they are also equal across thread counts."""
    env_mode = {} if mode == "fast" else {"RUSTFEP_FAST": "0"}
    text = set_value(case_text("pbc_npt"), "steps", 40)
    results = {}
    for label, env, cfg in (("t1", {"RUSTFEP_THREADS": "1"}, {}),
                            ("t4", {"RUSTFEP_THREADS": "4"}, {}),
                            ("set4", {}, {"threads": 4})):
        inp = setup_case(tmp_path / label, "pbc_npt", text)
        cfg = dict(cfg, inp=str(inp))
        if mode == "exact" and label == "set4":
            cfg["fast"] = False
            got = py(cfg, {})
        else:
            got = py(cfg, {**env, **env_mode})
        assert got["fast"] == (mode == "fast")
        assert got["threads"] == (1 if label == "t1" else 4)
        cli = cli_hashes(tmp_path / f"cli_{label}",
                         {"RUSTFEP_THREADS": "1" if label == "t1" else "4", **env_mode})
        files = {k: got[k] for k in cli}
        assert files == cli, label
        results[label] = files
    # both modes give the same bits on any thread count (fast: block-ordered sums;
    # exact: Q's serial order)
    assert results["t1"] == results["t4"] == results["set4"]


def test_set_threads_errors():
    script = r"""
import rustfep
rustfep.set_threads(2)
assert rustfep.threads() == 2
rustfep.set_threads(2)          # same count: fine
try:
    rustfep.set_threads(3)
except RuntimeError:
    print("refused")
"""
    e = {k: v for k, v in os.environ.items() if k != "RUSTFEP_THREADS"}
    p = subprocess.run([sys.executable, "-c", script], env=e, capture_output=True, text=True)
    assert p.returncode == 0 and p.stdout.strip() == "refused", p.stderr
    e["RUSTFEP_THREADS"] = "4"
    p = subprocess.run([sys.executable, "-c", "import rustfep\ntry:\n    rustfep.set_threads(2)\n"
                        "except ValueError:\n    print('env wins')"],
                       env=e, capture_output=True, text=True)
    assert p.stdout.strip() == "env wins", p.stderr
