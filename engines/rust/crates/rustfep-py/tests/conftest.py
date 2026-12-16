"""Shared helpers for the rustfep Python tests (criteria P2-P10, docs/python-api.md).

The `rustfep` command these tests compare against: $RUSTFEP_BIN, default
<repo>/target/release/rustfep (build it from the same sources as the package).
Fixtures (Q main ebb00769): $RUSTFEP_REFERENCE, then $Q_FIXTURES_DIR, then
<repo>/reference/system, the order of rustfep::reference::fixtures_root (empty
variables are skipped).
"""

import os
from pathlib import Path
import re
import shutil
import subprocess

import pytest

REPO = Path(__file__).resolve().parents[3]
FIXTURE_VARS = ("RUSTFEP_REFERENCE", "Q_FIXTURES_DIR")


def _fixtures_root():
    for var in FIXTURE_VARS:
        if os.environ.get(var):
            return Path(os.environ[var])
    return REPO / "reference" / "system"


REFERENCE = _fixtures_root()
BIN = Path(os.environ.get("RUSTFEP_BIN", REPO / "target" / "release" / "rustfep")).resolve()

# name -> (input, topology, FEP file, restart file or None)
CASES = {
    "vacuum_seed": ("qdyn/vacuum_seed/run.inp", "benzene_arithmetic_synthetic.top",
                    "fep/benzene_fep_arithmetic_synthetic.fep", None),
    "vacuum_restart": ("qdyn/vacuum_restart/run.inp", "benzene_arithmetic_synthetic.top",
                       "fep/benzene_fep_arithmetic_synthetic.fep", "qdyn/vacuum_seed/final.re"),
    "pbc_npt": ("pbc/lig_box_npt_arithmetic_driver.inp", "pbc/lig_box_npt_arithmetic.top",
                "pbc/lig_box_npt_arithmetic.fep", None),
    "thrombin_seed": ("qdyn/thrombin_seed/run.inp", "solvated/thrombin.top",
                      "solvated/thrombin_mid.fep", None),
}


def pytest_configure(config):
    if not BIN.is_file():
        raise pytest.UsageError(f"rustfep command not found at {BIN} (set RUSTFEP_BIN)")
    if not REFERENCE.is_dir():
        raise pytest.UsageError(f"fixtures not found at {REFERENCE} "
                               "(set RUSTFEP_REFERENCE or Q_FIXTURES_DIR)")


def setup_case(directory, case, inp_text=None):
    """Copies a case's system into `directory` as system.top/system.fep(/restart.re), and
    its input as run.inp (or `inp_text`). Returns the input path."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    inp, top, fep, restart = CASES[case]
    shutil.copy(REFERENCE / top, directory / "system.top")
    shutil.copy(REFERENCE / fep, directory / "system.fep")
    if restart:
        shutil.copy(REFERENCE / restart, directory / "restart.re")
    text = inp_text if inp_text is not None else (REFERENCE / inp).read_text()
    (directory / "run.inp").write_text(text)
    return directory / "run.inp"


def case_text(case):
    return (REFERENCE / CASES[case][0]).read_text()


def run_cli(directory, inp="run.inp", env=None, args=()):
    """`rustfep qdyn inp [args]` in `directory`; returns the log without the timing line."""
    e = dict(os.environ)
    e.update(env or {})
    p = subprocess.run([str(BIN), "qdyn", inp, *args], cwd=directory, env=e,
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    return "".join(line + "\n" for line in p.stdout.splitlines()
                   if not line.startswith("MD loop:"))


def run_qfep_cli(directory, inp, *args):
    p = subprocess.run([str(BIN), "qfep", *args], cwd=directory, input=Path(inp).read_text(),
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    return p.stdout


# ---- plain-text edits of a qdyn input, independent of the package's own editor

def set_value(text, key, value):
    """Sets `key value` on the line starting with key (anywhere), or removes it (None)."""
    pattern = re.compile(rf"^{re.escape(key)}[ \t]+.*$", re.M)
    assert pattern.search(text), f"{key} not in input"
    if value is None:
        return pattern.sub("", text)
    return pattern.sub(f"{key:<25} {value}", text, count=1)


def set_file(text, key, value):
    """Sets `key value` in the [files] section (added if absent)."""
    head, files = text.split("[files]", 1)
    body, sep, rest = files.partition("\n[")
    lines = [line for line in body.splitlines() if line.split()[:1] != [key]]
    if value is not None:
        lines.insert(1, f"{key:<25} {value}")
    return head + "[files]" + "\n".join(lines) + "\n" + (sep + rest if sep else "")


def set_lambdas(text, lambdas):
    head, rest = text.split("[lambdas]", 1)
    body, sep, tail = rest.partition("\n[")
    return (head + "[lambdas]\n" + " ".join(f"{x:.3f}" for x in lambdas) + "\n"
            + ("\n[" + tail if sep else ""))


def continuation(text, restart):
    """A follow-on input: no seed or initial temperature, starting from `restart`."""
    for key in ("random_seed", "initial_temperature"):
        if re.search(rf"^{key}\b", text, re.M):
            text = set_value(text, key, None)
    return set_file(text, "restart", restart)


def read(path):
    return Path(path).read_bytes()


def assert_same_files(a, b, names):
    for name in names:
        x, y = read(Path(a) / name), read(Path(b) / name)
        assert x == y, f"{name} differs ({len(x)} vs {len(y)} bytes)"
