"""Train the CPU PGO pilot on three driver inputs outside the timing set.

Run under scripts/bench/locked.py with the instrumented executable and a
fresh raw-profile directory. Each process gets its own LLVM profile.
"""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

from refactor_identity import ROOT, setup_fixture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("profiles", type=Path)
    args = parser.parse_args()
    exe = args.executable.resolve()
    profiles = args.profiles.resolve()
    profiles.mkdir(parents=True, exist_ok=False)
    for case in ("solvent/na_water_geometric", "qatom/na_water_rcq",
                 "pbc/lig_box_arithmetic"):
        with tempfile.TemporaryDirectory(dir=ROOT / "build") as run:
            setup_fixture(Path(run), case)
            for fast, threads in ((1, 1), (1, 4), (0, 4)):
                profile = profiles / f"{case.split('/')[-1]}-{fast}-{threads}-%p.profraw"
                env = dict(os.environ, LLVM_PROFILE_FILE=str(profile),
                           RUSTFEP_THREADS=str(threads), RUSTFEP_FAST=str(fast),
                           RUSTFEP_METAL="0")
                subprocess.run([exe, "qdyn", "run.inp"], cwd=run, env=env,
                               stdout=subprocess.DEVNULL, check=True)


if __name__ == "__main__":
    main()
