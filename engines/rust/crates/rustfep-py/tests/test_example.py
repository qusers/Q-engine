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
    assert (tmp_path / "energies.csv").is_file() and (tmp_path / "after_windows.re").is_file()
