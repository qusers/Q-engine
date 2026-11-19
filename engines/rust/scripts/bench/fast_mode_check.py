"""Criterion T9.4 (a) and the exact-mode identity of (e)
(docs/overnight-plan.md): thread-count invariance of the opt-in fast mode.

Thrombin benchmark input with `energy 5`, STEPS steps (default 600):
- fast mode (RUSTFEP_FAST=1) on 1, 2, 4 and 10 threads and a second run on
  4 threads: final.re, run.en and the log without timing lines must be
  byte-identical;
- default mode on 1 and 4 threads: final.re and run.en byte-identical to
  the reference qdyn build's (build/qdyn/src/q6/qdyn).

  python3 scripts/bench/fast_mode_check.py [--steps 600]
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
SOLVATED = ROOT / "reference/system/solvated"
WORK = ROOT / "build/fast_check"
RUSTFEP = ROOT / "target/release/rustfep"
QDYN = ROOT / "build/qdyn/src/q6/qdyn"


def run(name, steps, cmd, env):
    d = WORK / name
    d.mkdir(parents=True, exist_ok=True)
    text = json.loads((SOLVATED / "thrombin_relaxed.json").read_text())["input"]
    text = text.replace("steps                     5001", f"steps                     {steps}")
    text = text.replace("energy                    0", "energy                    5")
    text = text.replace("final                     final.re",
                        "final                     final.re\nenergy                    run.en")
    assert "run.en" in text and f"steps                     {steps}" in text
    (d / "run.inp").write_text(text)
    shutil.copyfile(SOLVATED / "thrombin.top", d / "system.top")
    shutil.copyfile(SOLVATED / "thrombin_mid.fep", d / "system.fep")
    shutil.copyfile(SOLVATED / "thrombin_relaxed.re", d / "restart.re")
    with open(d / "run.log", "w") as log:
        # The CPU modes unless a caller asks for the Metal path (metal_check.py).
        subprocess.run(cmd, cwd=d, stdout=log, stderr=subprocess.STDOUT,
                       env={**os.environ, "RUSTFEP_METAL": "0", **env}, check=True)
    lines = [l for l in (d / "run.log").read_text().splitlines() if " ms" not in l and "threads" not in l.lower()]
    return (d / "final.re").read_bytes(), (d / "run.en").read_bytes(), "\n".join(lines)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--steps", type=int, default=600)
    steps = a.parse_args().steps
    rust = [str(RUSTFEP), "qdyn", "run.inp"]
    ok = True
    fast = {n: run(f"fast_{n}", steps, rust, {"RUSTFEP_THREADS": n.split("_")[0], "RUSTFEP_FAST": "1"})
            for n in ("1", "2", "4", "10", "4_again")}
    for n, r in fast.items():
        same = [r[k] == fast["1"][k] for k in range(3)]
        ok &= all(same)
        print(f"fast, {n:8s} threads: final.re {same[0]}, run.en {same[1]}, log {same[2]} (identical to 1 thread)")
    q = run("q", steps, [str(QDYN), "run.inp"], {})
    for n in ("1", "4"):
        r = run(f"exact_{n}", steps, rust, {"RUSTFEP_THREADS": n, "RUSTFEP_FAST": "0"})
        same = [r[k] == q[k] for k in range(2)]
        ok &= all(same)
        print(f"default, {n} threads: final.re {same[0]}, run.en {same[1]} (identical to Q)")
    differs = fast["1"][0] != q[0]
    print(f"fast mode differs from Q in final.re (expected): {differs}")
    print("T9.4 (a) and exact-mode identity:", "met" if ok else "NOT met")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
