"""The documented example runs (docs/python-api.md)."""

from pathlib import Path
import subprocess
import sys


def test_example_runs(tmp_path):
    script = Path(__file__).resolve().parents[1] / "examples" / "fep_windows.py"
    p = subprocess.run([sys.executable, str(script), str(tmp_path)], capture_output=True,
                       text=True)
    assert p.returncode == 0, p.stderr
    assert "# Part 1: Free energy perturbation summary" in p.stdout
    for name in ("energy_table.csv", "energies.csv", "after_windows.re"):
        assert (tmp_path / name).is_file(), name
