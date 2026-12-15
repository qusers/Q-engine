"""Criterion C6 (specifications/lincs-settle.md): thread-count invariance of the Q dev
constraint solvers, with the release CLI (target/release/rustfep).

- Exact mode (RUSTFEP_FAST=0) on 1, 2, 3 and 4 threads: run.en, run.dcd and
  final.re of the fixture cases lincs_water, default_h_l5 and thrombin_lincs
  byte-identical to Q dev's (reference/system/constraints/).
- Fast mode (RUSTFEP_FAST=1) on 1, 2, 3 and 4 threads: thrombin_lincs files
  identical to each other.

Exits 1 on any difference.

  python3 scripts/bench/locked.py python3 scripts/bench/constraint_threads.py
"""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
CASES = ROOT / "reference/system/constraints"
WORK = ROOT / "build/constraint_threads"
RUSTFEP = ROOT / "target/release/rustfep"
FILES = ["run.en", "run.dcd", "final.re"]


def run(case, threads, fast):
    d = WORK / f"{case}_t{threads}_f{int(fast)}"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    for f in ["run.inp", "system.top", "system.fep", "restart.re"]:
        if (CASES / case / f).exists():
            shutil.copyfile(CASES / case / f, d / f)
    env = dict(os.environ, RUSTFEP_THREADS=str(threads), RUSTFEP_FAST="1" if fast else "0")
    out = subprocess.run([str(RUSTFEP), "qdyn", "run.inp"], cwd=d, env=env, capture_output=True,
                         text=True)
    if out.returncode:
        raise RuntimeError(f"{d.name}: {out.stderr[-2000:]}")
    return {f: hashlib.sha256((d / f).read_bytes()).hexdigest() for f in FILES}


def main():
    ok = True
    for case in ["lincs_water", "default_h_l5", "thrombin_lincs"]:
        want = {f: hashlib.sha256((CASES / case / f).read_bytes()).hexdigest() for f in FILES}
        for t in [1, 2, 3, 4]:
            same = run(case, t, False) == want
            ok &= same
            print(f"exact {case} threads {t}: {'identical to Q dev' if same else 'DIFFERS'}")
    first = None
    for t in [1, 2, 3, 4]:
        got = run("thrombin_lincs", t, True)
        first = first or got
        same = got == first
        ok &= same
        print(f"fast thrombin_lincs threads {t}: {'identical to 1 thread' if same else 'DIFFERS'}")
    shutil.rmtree(WORK)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
